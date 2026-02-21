"""
FinRAG v2 Ingestion — Multi-Source God-Tier Pipeline

Supported content types:
  pdf     — Drop PDFs in FUND/FinBooks/
  article — Any web URL (scraped via firecrawl)
  notion  — Notion-exported .md files in FUND/FinNotion/ or Notion URLs
  social  — Twitter/X threads, Reddit posts, or any social URL

Commands:
  python ingest.py              # ingest all folders (incremental)
  python ingest.py --force      # re-index from scratch

Programmatic (from run.py):
  from ingest import ingest_all, ingest_single
  ingest_all(force=False)       # scan all 4 content folders
  ingest_single("https://...")  # add one URL immediately
  ingest_single("/path/to/file.pdf")
"""

import hashlib
import json
import pickle
import re
import sys
import time
from pathlib import Path

import bm25s
import lancedb
import numpy as np
import pyarrow as pa
import scipy.sparse as sp
from FlagEmbedding import BGEM3FlagModel
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))
from config import (
    BOOKS_DIR, ARTICLES_DIR, NOTION_DIR, SOCIAL_DIR,
    LANCE_DIR, BM25_PATH, BM25_DIR, SPARSE_PATH, TABLE_NAME,
    EMBED_MODEL, EMBED_DIM, SPARSE_DIM,
    CHUNK_SIZE, CHUNK_OVERLAP, MIN_CHUNK,
)
from extractors.base import ExtractedDoc


# ── Singleton model cache ─────────────────────────────────────────────────

_embed_model = None

def _get_embed_model() -> BGEM3FlagModel:
    global _embed_model
    if _embed_model is None:
        print(f"  Loading BGE-M3 ({EMBED_MODEL})...")
        _embed_model = BGEM3FlagModel(EMBED_MODEL, use_fp16=True)
        print("  BGE-M3 loaded.")
    return _embed_model


# ── Schema migration ──────────────────────────────────────────────────────

def _migrate_schema(db) -> None:
    """
    Add content_type and url columns to existing table if not present.
    Idempotent — safe to call on every ingest run.
    Backfills all existing chunks (PDFs) with content_type='pdf', url=''.
    """
    if TABLE_NAME not in db.table_names():
        return  # Table doesn't exist yet — schema applied at creation time

    tbl = db.open_table(TABLE_NAME)
    existing_fields = {f.name for f in tbl.schema}
    new_fields = []

    if "content_type" not in existing_fields:
        new_fields.append(pa.field("content_type", pa.string()))
    if "url" not in existing_fields:
        new_fields.append(pa.field("url", pa.string()))
    if "sparse_vector" not in existing_fields:
        new_fields.append(pa.field("sparse_vector", pa.string()))

    if not new_fields:
        return  # Already migrated

    print(f"  Migrating schema: adding {[f.name for f in new_fields]}...")
    defaults = {"content_type": "'pdf'", "url": "''", "sparse_vector": "'{}'"}
    tbl.add_columns({f.name: defaults.get(f.name, "''") for f in new_fields})
    print(f"  Schema migrated. Existing {len(tbl.to_pandas()):,} chunks backfilled.")


# ── Chunking ──────────────────────────────────────────────────────────────

def chunk_text(text: str, source: str, page: int) -> list[dict]:
    """
    Word-level chunking with overlap. Tries to break at sentence boundaries.
    Shared by both PDF and web content paths.
    """
    words = text.split()
    chunks = []
    i = 0

    while i < len(words):
        end = min(i + CHUNK_SIZE, len(words))
        chunk_words = words[i:end]

        # Try to break at a sentence boundary near the end
        if end < len(words):
            for j in range(len(chunk_words) - 1, max(len(chunk_words) - 80, 0), -1):
                if chunk_words[j].endswith(('.', '!', '?', '."', '."')):
                    chunk_words = chunk_words[:j + 1]
                    break

        chunk_str = " ".join(chunk_words)
        if len(chunk_words) >= MIN_CHUNK:
            chunks.append({
                "text": chunk_str,
                "source": source,
                "page": page,
                "word_count": len(chunk_words),
            })

        step = len(chunk_words) - CHUNK_OVERLAP if len(chunk_words) > CHUNK_OVERLAP else len(chunk_words)
        i += step

    return chunks


def chunk_id(source: str, page: int, idx: int) -> str:
    """Deterministic MD5 chunk identifier. Stable across re-ingests."""
    key = f"{source}::{page}::{idx}"
    return hashlib.md5(key.encode()).hexdigest()


def chunk_text_from_doc(doc: ExtractedDoc) -> list[dict]:
    """
    Unified chunking for any ExtractedDoc.
    Maps section_idx → 'page' field (never null, safe for retrieve.py).
    Attaches content_type and url to every chunk for LanceDB storage.
    """
    all_chunks = []
    for section in doc.sections:
        chunks = chunk_text(
            text=section["text"],
            source=doc.source,
            page=section["section_idx"],
        )
        for j, chunk in enumerate(chunks):
            cid = chunk_id(doc.source, section["section_idx"], j)
            chunk["chunk_id"]     = cid
            chunk["content_type"] = doc.content_type
            chunk["url"]          = doc.url
        all_chunks.extend(chunks)
    return all_chunks


# ── Dispatching ───────────────────────────────────────────────────────────

def _dispatch(path_or_url: str) -> ExtractedDoc | None:
    """
    Route a string (URL or file path) to the correct extractor.
    Returns ExtractedDoc or None on unrecognized/unsupported input.
    """
    s = path_or_url.strip()
    if s.startswith(("http://", "https://")):
        return _dispatch_url(s)
    else:
        return _dispatch_file(Path(s))


def _dispatch_url(url: str) -> ExtractedDoc | None:
    """Detect platform/site from URL pattern and call correct extractor."""
    from extractors.social import TWITTER_PATTERN, REDDIT_PATTERN

    if TWITTER_PATTERN.match(url) or "reddit.com" in url:
        from extractors.social import extract_social
        return extract_social(url)
    elif "notion.so" in url or "notion.site" in url:
        from extractors.notion import extract_notion_url
        return extract_notion_url(url)
    else:
        from extractors.article import extract_article
        return extract_article(url)


def _dispatch_file(path: Path) -> ExtractedDoc | None:
    """Detect content type from file extension (and parent folder name)."""
    if not path.exists():
        print(f"  [ERROR] File not found: {path}")
        return None

    ext    = path.suffix.lower()
    parent = path.parent.name.lower()

    if ext == ".pdf":
        from extractors.pdf import extract_pdf
        return extract_pdf(path)

    elif ext in (".md", ".markdown", ".txt"):
        if "notion" in parent:
            from extractors.notion import extract_notion_file
            return extract_notion_file(path)
        elif "social" in parent:
            # Pre-scraped social content saved as .md
            from extractors.notion import extract_notion_file
            doc = extract_notion_file(path)
            doc.content_type = "social"
            return doc
        else:
            # FinArticles/ or unknown — treat as article
            from extractors.notion import extract_notion_file
            doc = extract_notion_file(path)
            doc.content_type = "article"
            return doc

    else:
        print(f"  [WARN] Unsupported file type: {ext} ({path.name})")
        return None


# ── Core embed + store ────────────────────────────────────────────────────

def _embed_and_store(chunks: list[dict], model: BGEM3FlagModel, db) -> None:
    """Embed chunks with BGE-M3 (dense + sparse) and store in LanceDB."""
    texts = [c["text"] for c in chunks]
    batch_size = 32
    all_dense = []
    all_sparse = []

    for start in tqdm(range(0, len(texts), batch_size), desc="  embedding"):
        batch = texts[start:start + batch_size]
        output = model.encode(
            batch,
            batch_size=batch_size,
            max_length=8192,
            return_dense=True,
            return_sparse=True,
            return_colbert_vecs=False,
        )
        all_dense.extend(output["dense_vecs"])
        # lexical_weights: List[Dict[str, float]] — token_id -> weight
        all_sparse.extend(output["lexical_weights"])

    records = []
    for chunk, emb, sparse in zip(chunks, all_dense, all_sparse):
        # Store sparse weights as JSON string: {"token_id": weight, ...}
        sparse_json = json.dumps(
            {str(k): round(float(v), 5) for k, v in sparse.items()},
            separators=(",", ":"),
        )
        records.append({
            "chunk_id":       chunk["chunk_id"],
            "text":           chunk["text"],
            "source":         chunk["source"],
            "page":           int(chunk["page"]),
            "word_count":     int(chunk["word_count"]),
            "vector":         emb.tolist() if hasattr(emb, "tolist") else list(emb),
            "sparse_vector":  sparse_json,
            "content_type":   chunk.get("content_type", "pdf"),
            "url":            chunk.get("url", ""),
        })

    if TABLE_NAME in db.table_names():
        tbl = db.open_table(TABLE_NAME)
        tbl.add(records)
    else:
        db.create_table(TABLE_NAME, records)


def _get_existing_ids(db) -> set[str]:
    """Return set of chunk_ids already in LanceDB."""
    if TABLE_NAME not in db.table_names():
        return set()
    tbl = db.open_table(TABLE_NAME)
    return set(tbl.to_pandas()["chunk_id"].tolist())


# ── BM25 Index ────────────────────────────────────────────────────────────

def _build_bm25(db) -> None:
    """
    Build (or rebuild) keyword + sparse indexes from all chunks in LanceDB.
    1. bm25s index (100-500x faster than rank_bm25)
    2. Scipy CSR sparse matrix from BGE-M3 lexical weights
    """
    tbl = db.open_table(TABLE_NAME)
    cols = ["chunk_id", "text"]
    has_sparse = "sparse_vector" in {f.name for f in tbl.schema}
    if has_sparse:
        cols.append("sparse_vector")

    df = tbl.to_pandas()[cols]
    corpus    = df["text"].tolist()
    chunk_ids = df["chunk_id"].tolist()

    # ── bm25s index ──
    print("  Building bm25s keyword index...")
    corpus_tokens = bm25s.tokenize(corpus, stopwords="en")
    bm25 = bm25s.BM25(method="robertson")
    bm25.index(corpus_tokens)

    BM25_DIR.mkdir(parents=True, exist_ok=True)
    bm25.save(str(BM25_DIR))

    # Also save chunk_ids mapping (bm25s doesn't track doc metadata)
    with open(BM25_DIR / "chunk_ids.pkl", "wb") as f:
        pickle.dump(chunk_ids, f)

    print(f"  bm25s index built: {len(corpus):,} documents")

    # ── Sparse CSR matrix (BGE-M3 lexical weights) ──
    if has_sparse:
        print("  Building sparse vector index (CSR matrix)...")
        rows, col_indices, data = [], [], []
        for i, sv_json in enumerate(df["sparse_vector"].tolist()):
            if not sv_json or sv_json == "{}":
                continue
            try:
                sv = json.loads(sv_json)
            except (json.JSONDecodeError, TypeError):
                continue
            for tok_id_str, weight in sv.items():
                rows.append(i)
                col_indices.append(int(tok_id_str))
                data.append(float(weight))

        csr = sp.csr_matrix(
            (data, (rows, col_indices)),
            shape=(len(chunk_ids), SPARSE_DIM),
        )
        sp.save_npz(str(SPARSE_PATH), csr)
        print(f"  Sparse index built: {csr.nnz:,} non-zero entries, {csr.shape}")
    else:
        print("  [WARN] No sparse_vector column — skipping sparse index build")


# ── Public API ─────────────────────────────────────────────────────────────

def ingest_single(path_or_url: str) -> int:
    """
    Ingest one item: a local file path or any URL.
    Immediately embeds + stores + rebuilds BM25.
    Returns the number of new chunks added (0 if already indexed).

    Examples:
      ingest_single("https://arxiv.org/abs/2301.07686")
      ingest_single("FUND/FinBooks/new-book.pdf")
      ingest_single("FUND/FinNotion/My Strategy Notes.md")
    """
    print(f"\n  Dispatching: {path_or_url}")

    try:
        doc = _dispatch(path_or_url)
    except Exception as e:
        print(f"  [ERROR] Could not extract content: {e}")
        return 0

    if doc is None:
        return 0
    if not doc.sections:
        print(f"  [WARN] No content extracted from {path_or_url}")
        return 0

    LANCE_DIR.mkdir(parents=True, exist_ok=True)
    db = lancedb.connect(str(LANCE_DIR))
    _migrate_schema(db)

    existing_ids = _get_existing_ids(db)
    chunks = chunk_text_from_doc(doc)
    new_chunks = [c for c in chunks if c["chunk_id"] not in existing_ids]

    if not new_chunks:
        print(f"  Already fully indexed: {doc.source} ({len(chunks)} chunks already present)")
        return 0

    print(f"  {len(new_chunks)} new chunks from {doc.source} [{doc.content_type}]")

    model = _get_embed_model()
    _embed_and_store(new_chunks, model, db)
    _build_bm25(db)

    print(f"  Done. Added {len(new_chunks)} chunks. Total: {len(existing_ids) + len(new_chunks):,}")
    return len(new_chunks)


def ingest_all(force: bool = False) -> None:
    """
    Scan all four content folders and ingest any new content.
    Incremental by default — skips already-indexed chunk IDs.
    Pass force=True to drop the existing index and rebuild from scratch.
    """
    t0 = time.time()
    print("\n" + "=" * 70)
    print("  FinRAG v2 — Multi-Source Ingestion Pipeline")
    print("  BGE-M3 embeddings | LanceDB | BM25 hybrid index")
    print("=" * 70 + "\n")

    LANCE_DIR.mkdir(parents=True, exist_ok=True)

    # Create content folders if they don't exist
    for d in (BOOKS_DIR, ARTICLES_DIR, NOTION_DIR, SOCIAL_DIR):
        d.mkdir(parents=True, exist_ok=True)

    model = _get_embed_model()
    print()

    db = lancedb.connect(str(LANCE_DIR))

    if force and TABLE_NAME in db.table_names():
        db.drop_table(TABLE_NAME)
        print("  Force mode: dropped existing table.\n")

    _migrate_schema(db)

    existing_ids = _get_existing_ids(db)
    if existing_ids:
        print(f"  Existing index: {len(existing_ids):,} chunks\n")

    # Content folder → file glob patterns
    scan_targets = [
        (BOOKS_DIR,    ["*.pdf"],              "pdf"),
        (ARTICLES_DIR, ["*.md", "*.txt"],      "article"),
        (NOTION_DIR,   ["*.md", "*.txt"],      "notion"),
        (SOCIAL_DIR,   ["*.md", "*.txt"],      "social"),
    ]

    all_new_chunks: list[dict] = []

    for folder, patterns, ctype in scan_targets:
        files = []
        for pat in patterns:
            files.extend(sorted(folder.glob(pat)))

        if not files:
            print(f"  [{ctype.upper()}] No files in {folder.name}/")
            continue

        print(f"  [{ctype.upper()}] {len(files)} file(s) in {folder.name}/")

        for i, fpath in enumerate(files):
            print(f"    [{i+1}/{len(files)}] {fpath.name}")

            doc = _dispatch_file(fpath)
            if doc is None:
                continue
            if not doc.sections:
                print(f"    ~ No content extracted")
                continue

            chunks = chunk_text_from_doc(doc)
            new_chunks = [c for c in chunks if c["chunk_id"] not in existing_ids]

            if new_chunks:
                print(f"    + {len(new_chunks)} new chunks")
                all_new_chunks.extend(new_chunks)
                # Track newly added IDs to avoid re-processing within this run
                for c in new_chunks:
                    existing_ids.add(c["chunk_id"])
            else:
                print(f"    ~ Already indexed")

        print()

    if not all_new_chunks:
        total = len(existing_ids)
        print(f"  No new content found. Total in index: {total:,}")
        if not BM25_PATH.exists():
            _build_bm25(db)
        elapsed = time.time() - t0
        print(f"\n  Done in {elapsed:.1f}s")
        print("=" * 70)
        return

    # Embed all new chunks in one pass (more GPU-efficient than per-file)
    print(f"  Embedding {len(all_new_chunks):,} new chunks with BGE-M3...")
    _embed_and_store(all_new_chunks, model, db)

    total = len(existing_ids)
    print(f"  Stored. Total chunks in index: {total:,}")

    _build_bm25(db)

    elapsed = time.time() - t0
    print(f"\n  Done in {elapsed:.1f}s")
    print(f"  BGE-M3 embeddings: {EMBED_DIM}-dim")
    print(f"  LanceDB table:     {TABLE_NAME}")
    print(f"  BM25 index:        {BM25_PATH}")
    print("=" * 70)


# ── Entry point ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    force = "--force" in sys.argv
    ingest_all(force=force)
