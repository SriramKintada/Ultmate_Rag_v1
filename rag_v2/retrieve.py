"""
FinRAG v2 Retrieval — SOTA Hybrid Search + Reranking

Architecture (Feb 2026):
  Query -> Query expansion (pseudo-relevance feedback)
       -> BGE-M3 encoding (dense + sparse)
       -> Leg 1: Dense vector search (LanceDB ANN, top-50)
       -> Leg 2: BGE-M3 sparse vector search (CSR dot-product, top-50)
       -> Leg 3: bm25s keyword search (top-50)
       -> Weighted Reciprocal Rank Fusion (3-leg, alpha-weighted)
       -> Qwen3-Reranker-0.6B cross-encoder reranking
       -> Top-10 chunks with sources + relevance scores

Usage:
    python retrieve.py "your question here"
    python retrieve.py "momentum strategy" --top 15
    python retrieve.py "volatility targeting" --sources
    python retrieve.py "pairs trading cointegration" --no-rerank
"""

import json
import pickle
import sys
import time
from collections import Counter
from pathlib import Path

import bm25s
import lancedb
import numpy as np
import scipy.sparse as sp
from FlagEmbedding import BGEM3FlagModel
from sentence_transformers import CrossEncoder

sys.path.insert(0, str(Path(__file__).parent))
from config import (
    LANCE_DIR, BM25_DIR, SPARSE_PATH, TABLE_NAME,
    EMBED_MODEL, RERANK_MODEL, SPARSE_DIM,
    INITIAL_K, RERANK_K, FINAL_K, RRF_K,
    ALPHA_DENSE, ALPHA_SPARSE, ALPHA_BM25,
    EXPANSION_K, EXPANSION_TERMS, ENABLE_EXPANSION,
)


# ── Singleton model cache (avoid reloading on repeated calls) ─────────────

_models = {}

def get_embed_model():
    if "embed" not in _models:
        _models["embed"] = BGEM3FlagModel(EMBED_MODEL, use_fp16=True)
    return _models["embed"]

def get_reranker():
    if "rerank" not in _models:
        _models["rerank"] = CrossEncoder(
            RERANK_MODEL,
            trust_remote_code=True,
            automodel_args={"dtype": "float16"},
        )
    return _models["rerank"]

def get_bm25():
    if "bm25" not in _models:
        bm25 = bm25s.BM25.load(str(BM25_DIR), mmap=True)
        with open(BM25_DIR / "chunk_ids.pkl", "rb") as f:
            chunk_ids = pickle.load(f)
        _models["bm25"] = {"bm25": bm25, "chunk_ids": chunk_ids}
    return _models["bm25"]

def get_sparse_index():
    if "sparse" not in _models:
        if SPARSE_PATH.exists():
            _models["sparse"] = sp.load_npz(str(SPARSE_PATH))
        else:
            _models["sparse"] = None
    return _models["sparse"]

def get_lance_table():
    if "table" not in _models:
        db = lancedb.connect(str(LANCE_DIR))
        _models["table"] = db.open_table(TABLE_NAME)
    return _models["table"]

def _get_id_to_row():
    """Cache the full DataFrame lookup for BM25/sparse searches."""
    if "id_to_row" not in _models:
        tbl = get_lance_table()
        df = tbl.to_pandas()
        _models["id_to_row"] = {row["chunk_id"]: row for _, row in df.iterrows()}
    return _models["id_to_row"]


# ── Query Expansion (Pseudo-Relevance Feedback) ──────────────────────────

def expand_query(query: str, k: int = EXPANSION_K, n_terms: int = EXPANSION_TERMS) -> str:
    """
    Pseudo-relevance feedback: retrieve top-k docs with the original query,
    extract the most frequent non-stopword terms, and append them to the query.
    This helps with ambiguous or short queries (+8-15% recall).
    """
    # Quick dense-only search for PRF docs
    model = get_embed_model()
    tbl = get_lance_table()

    query_emb = model.encode(
        [query], return_dense=True, return_sparse=False, return_colbert_vecs=False
    )["dense_vecs"][0]

    results = tbl.search(query_emb.tolist()).limit(k).to_pandas()

    if results.empty:
        return query

    # Extract top terms from PRF docs (TF-based, skip query terms + stopwords)
    query_terms = set(query.lower().split())
    stopwords = {
        "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
        "have", "has", "had", "do", "does", "did", "will", "would", "could",
        "should", "may", "might", "shall", "can", "to", "of", "in", "for",
        "on", "with", "at", "by", "from", "as", "into", "through", "during",
        "before", "after", "above", "below", "between", "out", "off", "over",
        "under", "again", "further", "then", "once", "here", "there", "when",
        "where", "why", "how", "all", "each", "every", "both", "few", "more",
        "most", "other", "some", "such", "no", "nor", "not", "only", "own",
        "same", "so", "than", "too", "very", "just", "because", "but", "and",
        "or", "if", "while", "this", "that", "these", "those", "it", "its",
        "we", "they", "them", "their", "he", "she", "him", "her", "i", "me",
        "my", "you", "your", "which", "what", "who", "whom",
    }

    term_freq = Counter()
    for text in results["text"].tolist():
        words = text.lower().split()
        for w in words:
            w_clean = w.strip(".,;:!?()[]{}\"'")
            if (
                len(w_clean) > 2
                and w_clean not in query_terms
                and w_clean not in stopwords
                and w_clean.isalpha()
            ):
                term_freq[w_clean] += 1

    expansion_terms = [term for term, _ in term_freq.most_common(n_terms)]
    if expansion_terms:
        expanded = query + " " + " ".join(expansion_terms)
        return expanded
    return query


# ── Dense Vector Search ───────────────────────────────────────────────────

def vector_search(query: str, k: int = INITIAL_K, query_emb=None) -> list[dict]:
    """Dense vector search using BGE-M3 embeddings via LanceDB ANN."""
    tbl = get_lance_table()

    if query_emb is None:
        model = get_embed_model()
        query_emb = model.encode(
            [query], return_dense=True, return_sparse=False, return_colbert_vecs=False
        )["dense_vecs"][0]

    results = (
        tbl.search(query_emb.tolist() if hasattr(query_emb, "tolist") else list(query_emb))
        .limit(k)
        .to_pandas()
    )

    return [
        {
            "chunk_id": row["chunk_id"],
            "text": row["text"],
            "source": row["source"],
            "page": int(row["page"]),
            "score": float(row.get("_distance", 0)),
        }
        for _, row in results.iterrows()
    ]


# ── Sparse Vector Search (BGE-M3 Lexical Weights) ────────────────────────

def sparse_search(query: str, k: int = INITIAL_K, query_sparse=None) -> list[dict]:
    """
    Sparse vector search using BGE-M3 lexical weights.
    Builds query vector, dot-products against CSR corpus matrix.
    """
    csr = get_sparse_index()
    if csr is None:
        return []  # No sparse index yet — graceful fallback

    bm25_data = get_bm25()
    chunk_ids = bm25_data["chunk_ids"]
    id_to_row = _get_id_to_row()

    if query_sparse is None:
        model = get_embed_model()
        output = model.encode(
            [query], return_dense=False, return_sparse=True, return_colbert_vecs=False
        )
        query_sparse = output["lexical_weights"][0]

    # Build query sparse vector
    q_indices = []
    q_data = []
    for tok_id_str, weight in query_sparse.items():
        tid = int(tok_id_str)
        if tid < SPARSE_DIM:
            q_indices.append(tid)
            q_data.append(float(weight))

    if not q_indices:
        return []

    q_vec = sp.csr_matrix(
        (q_data, ([0] * len(q_indices), q_indices)),
        shape=(1, SPARSE_DIM),
    )

    # Dot product: (1 x V) @ (N x V).T = (1 x N)
    scores = (q_vec @ csr.T).toarray().flatten()

    top_indices = np.argsort(scores)[::-1][:k]

    results = []
    for idx in top_indices:
        if scores[idx] <= 0:
            break
        if idx < len(chunk_ids):
            cid = chunk_ids[idx]
            if cid in id_to_row:
                row = id_to_row[cid]
                results.append({
                    "chunk_id": cid,
                    "text": row["text"],
                    "source": row["source"],
                    "page": int(row["page"]),
                    "score": float(scores[idx]),
                })

    return results


# ── BM25 Keyword Search (bm25s) ─────────────────────────────────────────

def bm25_search(query: str, k: int = INITIAL_K) -> list[dict]:
    """BM25 lexical search using bm25s (100-500x faster than rank_bm25)."""
    bm25_data = get_bm25()
    bm25 = bm25_data["bm25"]
    chunk_ids = bm25_data["chunk_ids"]
    id_to_row = _get_id_to_row()

    query_tokens = bm25s.tokenize([query], stopwords="en")
    doc_indices, scores = bm25.retrieve(query_tokens, k=k)

    # retrieve returns shape (n_queries, k) — we have 1 query
    results = []
    for idx, score in zip(doc_indices[0], scores[0]):
        idx = int(idx)
        score = float(score)
        if score <= 0 or idx < 0 or idx >= len(chunk_ids):
            continue
        cid = chunk_ids[idx]
        if cid in id_to_row:
            row = id_to_row[cid]
            results.append({
                "chunk_id": cid,
                "text": row["text"],
                "source": row["source"],
                "page": int(row["page"]),
                "score": score,
            })

    return results


# ── Weighted Reciprocal Rank Fusion (3-leg) ───────────────────────────────

def weighted_rrf(
    ranked_lists: list[list[dict]],
    weights: list[float],
    k: int = RRF_K,
) -> list[dict]:
    """
    Weighted RRF: alpha_i * 1/(k + rank_i) for each leg.
    Supports 2 or 3 legs (dense, sparse, bm25).
    """
    scores = {}
    docs = {}

    for alpha, ranked_list in zip(weights, ranked_lists):
        for rank, doc in enumerate(ranked_list, 1):
            cid = doc["chunk_id"]
            scores[cid] = scores.get(cid, 0.0) + alpha * 1.0 / (k + rank)
            if cid not in docs:
                docs[cid] = doc

    sorted_ids = sorted(scores.keys(), key=lambda x: scores[x], reverse=True)

    results = []
    for cid in sorted_ids:
        doc = docs[cid].copy()
        doc["rrf_score"] = round(scores[cid], 6)
        results.append(doc)

    return results


# ── Cross-Encoder Reranking (Qwen3-Reranker-0.6B) ────────────────────────

def rerank(query: str, candidates: list[dict], k: int = RERANK_K) -> list[dict]:
    """Rerank candidates using Qwen3-Reranker-0.6B cross-encoder."""
    if not candidates:
        return []

    reranker = get_reranker()

    # Build query-document pairs with Qwen3 instruction format
    pairs = []
    for c in candidates:
        pairs.append({
            "query": query,
            "document": c["text"],
        })

    # sentence-transformers CrossEncoder handles the prompt template
    scores = reranker.predict(
        [(p["query"], p["document"]) for p in pairs],
    )

    if isinstance(scores, (int, float)):
        scores = [scores]

    for candidate, score in zip(candidates, scores):
        candidate["rerank_score"] = round(float(score), 4)

    reranked = sorted(candidates, key=lambda x: x["rerank_score"], reverse=True)
    return reranked[:k]


# ── Full Hybrid Retrieval Pipeline ─────────────────────────────────────────

def hybrid_retrieve(
    query: str,
    use_reranker: bool = True,
    top_k: int = FINAL_K,
    verbose: bool = True,
) -> list[dict]:
    """The full SOTA pipeline:
    1. Query expansion (pseudo-relevance feedback)
    2. BGE-M3 encoding (dense + sparse in one pass)
    3. 3-leg retrieval: dense + sparse + bm25s
    4. Weighted Reciprocal Rank Fusion
    5. Qwen3-Reranker-0.6B cross-encoder reranking
    6. Return top-K results
    """
    t0 = time.time()

    # Step 0: Query expansion
    expanded_query = query
    if ENABLE_EXPANSION:
        if verbose:
            sys.stdout.buffer.write(b"  [0/5] Query expansion (PRF)...\n")
        expanded_query = expand_query(query)
        if expanded_query != query and verbose:
            sys.stdout.buffer.write(
                f"  -> expanded: {expanded_query[:120]}\n".encode("utf-8", errors="replace")
            )

    # Step 1: Encode query (dense + sparse in one pass)
    if verbose:
        sys.stdout.buffer.write(b"  [1/5] BGE-M3 encoding (dense + sparse)...\n")
    model = get_embed_model()
    q_output = model.encode(
        [expanded_query],
        return_dense=True,
        return_sparse=True,
        return_colbert_vecs=False,
    )
    q_dense = q_output["dense_vecs"][0]
    q_sparse = q_output["lexical_weights"][0]

    # Step 2: Dense vector search
    if verbose:
        sys.stdout.buffer.write(b"  [2/5] Dense vector search (LanceDB ANN)...\n")
    vec_results = vector_search(expanded_query, k=INITIAL_K, query_emb=q_dense)

    # Step 3: Sparse vector search + BM25
    if verbose:
        sys.stdout.buffer.write(b"  [3/5] Sparse + BM25 keyword search...\n")
    sparse_results = sparse_search(expanded_query, k=INITIAL_K, query_sparse=q_sparse)
    bm25_results = bm25_search(expanded_query, k=INITIAL_K)

    # Step 4: Weighted RRF
    if verbose:
        sys.stdout.buffer.write(b"  [4/5] Weighted Reciprocal Rank Fusion (3-leg)...\n")

    if sparse_results:
        fused = weighted_rrf(
            [vec_results, sparse_results, bm25_results],
            [ALPHA_DENSE, ALPHA_SPARSE, ALPHA_BM25],
        )
    else:
        # Fallback: 2-leg if no sparse index
        fused = weighted_rrf(
            [vec_results, bm25_results],
            [0.6, 0.4],
        )

    # Step 5: Reranking
    if use_reranker:
        if verbose:
            sys.stdout.buffer.write(b"  [5/5] Cross-encoder reranking (Qwen3-Reranker-0.6B)...\n")
        results = rerank(query, fused[:INITIAL_K], k=top_k)
    else:
        if verbose:
            sys.stdout.buffer.write(b"  [5/5] Skipping reranker\n")
        results = fused[:top_k]

    elapsed = time.time() - t0

    if verbose:
        sys.stdout.buffer.write(f"  Retrieved {len(results)} chunks in {elapsed:.1f}s\n".encode())
        sources = {}
        for c in results:
            sources[c["source"]] = sources.get(c["source"], 0) + 1
        sys.stdout.buffer.write(b"  Sources: ")
        parts = [f"{s} ({n})" for s, n in sorted(sources.items(), key=lambda x: -x[1])]
        sys.stdout.buffer.write(", ".join(parts).encode("utf-8", errors="replace"))
        sys.stdout.buffer.write(b"\n")

    return results


# ── Formatted Output ───────────────────────────────────────────────────────

def format_context(chunks: list[dict]) -> str:
    """Format retrieved chunks for LLM consumption."""
    parts = []
    for i, c in enumerate(chunks, 1):
        score_key = "rerank_score" if "rerank_score" in c else "rrf_score"
        score = c.get(score_key, 0)
        header = f"[{i}] {c['source']} | page {c['page']} | score {score}"
        parts.append(f"{header}\n{c['text']}")
    return "\n\n" + ("=" * 60) + "\n\n".join(parts)


def print_results(query: str, chunks: list[dict]):
    """Pretty-print retrieval results."""
    header = f"HYBRID RETRIEVAL | query: {repr(query)} | {len(chunks)} chunks"
    out = "=" * 70 + "\n" + header + "\n" + "=" * 70 + "\n\n"
    sys.stdout.buffer.write(out.encode("utf-8"))

    for i, c in enumerate(chunks, 1):
        score_key = "rerank_score" if "rerank_score" in c else "rrf_score"
        score = c.get(score_key, 0)
        line = f"[{i}] {c['source']} | page {c['page']} | score: {score}\n"
        sys.stdout.buffer.write(line.encode("utf-8", errors="replace"))
        preview = c["text"][:300].replace("\n", " ")
        sys.stdout.buffer.write(preview.encode("utf-8", errors="replace"))
        sys.stdout.buffer.write(b"\n\n" + b"-" * 60 + b"\n\n")


# ── CLI Entry Point ────────────────────────────────────────────────────────

if __name__ == "__main__":
    args = sys.argv[1:]
    if not args:
        print("Usage: python retrieve.py \"your query\" [--top N] [--sources] [--no-rerank]")
        sys.exit(1)

    top_k = FINAL_K
    sources_only = False
    use_reranker = True
    query_parts = []

    i = 0
    while i < len(args):
        if args[i] == "--top" and i + 1 < len(args):
            top_k = int(args[i + 1])
            i += 2
        elif args[i] == "--sources":
            sources_only = True
            i += 1
        elif args[i] == "--no-rerank":
            use_reranker = False
            i += 1
        else:
            query_parts.append(args[i])
            i += 1

    query = " ".join(query_parts)

    if sources_only:
        results = hybrid_retrieve(query, use_reranker=use_reranker, top_k=30, verbose=False)
        seen = {}
        for c in results:
            seen[c["source"]] = seen.get(c["source"], 0) + 1
        for src, count in sorted(seen.items(), key=lambda x: -x[1]):
            sys.stdout.buffer.write(f"{src}  ({count} chunks)\n".encode("utf-8", errors="replace"))
    else:
        results = hybrid_retrieve(query, use_reranker=use_reranker, top_k=top_k)
        print_results(query, results)
