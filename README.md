# Ultimate RAG v2 — SOTA Hybrid Retrieval-Augmented Generation

A production-grade, state-of-the-art RAG pipeline built for financial research, featuring **BGE-M3 hybrid embeddings**, **3-leg Weighted Reciprocal Rank Fusion**, **Qwen3-Reranker**, **LanceDB**, and **Claude-powered AI enrichment**. Ingests PDFs, web articles, Notion exports, and social content into a unified, deeply indexed knowledge base.

---

## Table of Contents

- [Overview](#overview)
- [SOTA Component Stack](#sota-component-stack)
- [Architecture and Flow Diagrams](#architecture-and-flow-diagrams)
  - [System Overview](#system-overview)
  - [Ingestion Pipeline](#ingestion-pipeline)
  - [Retrieval Pipeline 5-Stage](#retrieval-pipeline-5-stage)
  - [AI Enrichment Pipeline](#ai-enrichment-pipeline)
- [Directory Structure](#directory-structure)
- [Quick Start](#quick-start)
- [Content Sources](#content-sources)
- [Configuration Reference](#configuration-reference)
- [Database Schema](#database-schema)
- [CLI Reference](#cli-reference)
- [Hardware Requirements](#hardware-requirements)
- [Key Design Decisions](#key-design-decisions)
- [Research Foundations](#research-foundations)

---

## Overview

This system builds a **deeply indexed financial knowledge base** from heterogeneous sources — academic PDFs, web articles, Notion pages, Reddit threads, and more — and exposes a **multi-stage hybrid search** that beats any single-method retrieval by wide margins.

The pipeline is designed around three core insights:

1. **No single retrieval method wins everything.** Dense vectors find semantically similar text. Sparse/lexical vectors find exact terminology. BM25 catches rare keyword matches. Fusing all three outperforms any one alone.

2. **Reranking closes the recall-precision gap.** A cross-encoder sees both query and document together, producing much more accurate relevance scores than bi-encoder embeddings alone.

3. **Metadata enrichment compounds over time.** Claude-generated context, topic tags, and key concepts improve retrieval accuracy and enable richer downstream LLM responses.

---

## SOTA Component Stack

| Layer | Component | Why This Choice |
|-------|-----------|-----------------|
| **Embedding Model** | `BAAI/bge-m3` (568M, 1024-dim) | Only model producing **dense + sparse + multi-vector** in a single forward pass. Dominates MTEB benchmarks. |
| **Sparse Embeddings** | BGE-M3 Lexical Weights (250k-dim CSR) | Token-level weights from the same model — no separate sparse model needed. |
| **Keyword Search** | `bm25s` (Robertson BM25) | 100-500x faster than `rank_bm25`; memory-efficient index format; English stopword filtering. |
| **Fusion Method** | Weighted RRF — 3 legs | Proven to outperform linear score combination; robust to score scale differences across retrieval systems. |
| **Reranker** | `Qwen3-Reranker-0.6B` (seq-cls) | +8.8 MTEB points over `bge-reranker-v2-m3`; efficient at 0.6B params; runs via `sentence-transformers CrossEncoder`. |
| **Vector Store** | LanceDB (Apache Arrow) | Embedded, persistent, no cloud cost; columnar storage; efficient ANN on float32[1024]. |
| **Query Expansion** | Pseudo-Relevance Feedback (PRF) | +8-15% recall on short/ambiguous queries by mining expansion terms from top-3 initial results. |
| **PDF Parser** | PyMuPDF (`fitz`) | Dramatically more accurate than `pypdf` on academic papers: handles multi-column, footnotes, references. |
| **AI Enrichment** | Claude (`anthropic` API) | Chunk context, topic tags, key concepts, doc summaries — inspired by Anthropic's Contextual Retrieval research (49-67% failure reduction). |

---

## Architecture and Flow Diagrams

### System Overview

```
+-------------------------------------------------------------------------+
|                         ULTIMATE RAG v2                                 |
|                                                                         |
|  CONTENT SOURCES         PIPELINE CORE             OUTPUTS              |
|  -----------------       ------------              -------              |
|  +---------------+       +----------+            +------------+         |
|  |  PDF Books    +------->  Ingest  +----------->  LanceDB   |         |
|  |  (.pdf)       |       | Pipeline |            | .lancedb_v2|         |
|  +---------------+       +----+-----+            | 7,618+ chk |         |
|  +---------------+            |                  | 1024-dim   |         |
|  |  Web Articles +----------->+                  | float32    |         |
|  |  (URL / .md)  |       +----v-----+            +------+-----+         |
|  +---------------+       |  BGE-M3  |                   |               |
|  +---------------+       |  Embed   |            +------v-----+         |
|  |  Notion Pages +------->  dense + |            | BM25s Index|         |
|  |  (URL / .md)  |       |  sparse  |            | + Sparse   |         |
|  +---------------+       +----+-----+            | CSR Matrix |         |
|  +---------------+            |                  +------------+         |
|  |  Social Media +----------->+                                         |
|  |  Twitter/     |       +----v-----+            QUERY INTERFACE        |
|  |  Reddit/etc   |       |  Enrich  |            +------------+         |
|  +---------------+       |  Claude  |            |  Hybrid    |         |
|                           +----------+            |  Retrieve  |         |
|                                                   |  + Rerank  |         |
|                                                   +------------+         |
+-------------------------------------------------------------------------+
```

---

### Ingestion Pipeline

```
  Input (PDF / URL / .md file)
          |
          v
  +------------------------------------------+
  |            DISPATCH ROUTER               |
  |                                          |
  |  .pdf file       -->  PDFExtractor       |
  |  http/https URL  -->  ArticleExtractor   |
  |                       NotionExtractor    |
  |                       SocialExtractor    |
  |  .md in FinNotion/  --> NotionExtractor  |
  |  .md in FinSocial/  --> SocialExtractor  |
  |  .md in FinArticles/--> ArticleExtractor |
  +-------------------+----------------------+
                      |
                      v
  +------------------------------------------+
  |              EXTRACTORS                  |
  |                                          |
  |  PDF:     PyMuPDF (fitz)                 |
  |           -> 1 section per page          |
  |           -> clean whitespace/artifacts  |
  |                                          |
  |  Article: firecrawl CLI  (primary)       |
  |           -> urllib fallback             |
  |           -> H2/H3 header splitting      |
  |                                          |
  |  Notion:  Notion API (if key set)        |
  |           -> firecrawl fallback          |
  |           -> H1/H2/divider splitting     |
  |                                          |
  |  Social:  Twitter  -> firecrawl + JS     |
  |           Reddit   -> public JSON API    |
  |           Other    -> ArticleExtractor   |
  +-------------------+----------------------+
                      |
                      v  ExtractedDoc(sections, source, content_type, url)
  +------------------------------------------+
  |               CHUNKER                    |
  |                                          |
  |  Strategy:    word-level sliding window  |
  |  chunk_size   = 768 words                |
  |  overlap      = 128 words                |
  |  min_chunk    = 40 words                 |
  |                                          |
  |  chunk_id = MD5(source::page::chunk_idx) |
  |  -> deterministic, stable, dedup-safe    |
  +-------------------+----------------------+
                      |
                      v  [list of chunk dicts]
  +------------------------------------------+
  |          BGE-M3 EMBEDDING                |
  |          batch_size=32, FP16             |
  |                                          |
  |   dense_vecs      lexical_weights        |
  |   float32[1024]   Dict[tok_id -> float]  |
  +--------+-----------------+---------------+
           |                 |
           v                 v
  +-----------+   +------------------+   +-------------+
  |  LanceDB  |   | Sparse CSR Matrix|   | bm25s Index |
  | columnar  |   | scipy.sparse     |   | Robertson   |
  | ANN-ready |   | shape: N x250002 |   | BM25        |
  +-----------+   +------------------+   +-------------+
```

---

### Retrieval Pipeline 5-Stage

```
  User Query
      "volatility targeting with GARCH models"
          |
  ========================================================
  STAGE 0  QUERY EXPANSION  (Pseudo-Relevance Feedback)
  ========================================================
          |
          |  1. Fast dense search on original query -> top-3 docs
          |  2. TF analysis of those docs -> 8 expansion terms
          |     (skip stopwords, query terms, non-alpha)
          |  3. Append top terms -> expanded query string
          |
          |  Result:
          |  "volatility targeting with GARCH models
          |   realized variance conditional heteroskedasticity
          |   risk parity leverage scaling"
          |
  ========================================================
  STAGE 1  BGE-M3 ENCODE  (dense + sparse, single pass)
  ========================================================
          |
          |  query_dense  : float32[1024]
          |  query_sparse : Dict[token_id -> weight]
          |
  ========================================================
  STAGE 2  3-LEG PARALLEL RETRIEVAL  (50 candidates each)
  ========================================================
          |
     +----+--------------------+-----------------+
     |    |                    |                 |
     v    v                    v                 v
  +----------+         +-------------+    +------------+
  | LEG 1    |         | LEG 2       |    | LEG 3      |
  | DENSE    |         | SPARSE      |    | BM25       |
  |          |         |             |    |            |
  | LanceDB  |         | CSR dot     |    | bm25s      |
  | ANN      |         | product     |    | .retrieve  |
  | L2 sim   |         | query_sparse|    | Robertson  |
  | 1024-dim |         | @ corpus.T  |    | BM25       |
  |          |         |             |    |            |
  | top-50   |         | top-50      |    | top-50     |
  +----+-----+         +------+------+    +-----+------+
       |                      |                 |
  ========================================================
  STAGE 3  WEIGHTED RECIPROCAL RANK FUSION
  ========================================================
          |
          |  fused_score(doc) =
          |    0.45 * 1/(60 + rank_dense)   <- semantic meaning
          |  + 0.30 * 1/(60 + rank_sparse)  <- lexical precision
          |  + 0.25 * 1/(60 + rank_bm25)    <- keyword recall
          |
          |  -> Deduplicate, merge, sort by fused_score
          |  -> Forward top-50 unique candidates
          |
  ========================================================
  STAGE 4  CROSS-ENCODER RERANKING  (Qwen3-Reranker-0.6B)
  ========================================================
          |
          |  Input : top-15 RRF candidates
          |  Model : tomaarsen/Qwen3-Reranker-0.6B-seq-cls
          |          CrossEncoder, FP16
          |  Pairs : (query, chunk_text) x 15
          |  Output: relevance_score per pair
          |
          |  -> Sort by rerank_score -> top-10 final results
          |
  ========================================================
  OUTPUT   Top-10 reranked chunks with scores
  ========================================================

  +-----+------------------------------------+--------+------+--------+
  | Rank| Source                             | Score  | Page | Type   |
  +-----+------------------------------------+--------+------+--------+
  |  1  | VolatilityStrategies.pdf           | 0.9821 |  47  | pdf    |
  |  2  | arxiv.org/2301.07686               | 0.9654 |   0  | article|
  |  3  | ManagedFutures.pdf                 | 0.9418 |  12  | pdf    |
  | ... | ...                                | ...    | ...  | ...    |
  +-----+------------------------------------+--------+------+--------+
```

---

### AI Enrichment Pipeline

```
  LanceDB (7,618+ chunks)
          |
          |  python run.py enrich-status
          v
  +-----------------------------------------------------------+
  |  ENRICHMENT STATUS                                        |
  |                                                           |
  |  chunk_context  [################--------]  60% (4571)   |
  |  topic_tags     [################--------]  60% (4571)   |
  |  key_concepts   [################--------]  60% (4571)   |
  |  doc_summary    [###########################-]  95%       |
  |  difficulty     [################--------]  60% (4571)   |
  +-----------------------------------------------------------+
          |
          |  python run.py enrich-scan --batch 15
          v
  +-----------------------------------------------------------+
  |  SCAN PHASE                                               |
  |                                                           |
  |  Find un-enriched chunks (chunk_context IS NULL)          |
  |  Build batch of N chunks                                  |
  |  Write -> .enrich_queue.json                              |
  |                                                           |
  |  {                                                        |
  |    "type": "chunks",                                      |
  |    "total_remaining": 3047,                               |
  |    "instructions": "Generate 5 enrichments per chunk...", |
  |    "topic_taxonomy": ["momentum", "GARCH", ...],          |
  |    "chunks": [{"chunk_id": "...", "text": "..."}]         |
  |  }                                                        |
  +-----------------------------------------------------------+
          |
          |  Claude reads queue -> generates enrichments
          v
  +-----------------------------------------------------------+
  |  CLAUDE ENRICHMENT PHASE                                  |
  |                                                           |
  |  chunk_context  ->  1-2 sentences placing chunk in doc    |
  |  topic_tags     ->  ["volatility_targeting", "GARCH"]     |
  |  key_concepts   ->  ["GARCH(1,1)", "realized variance"]   |
  |  doc_summary    ->  4-5 sentence source document summary  |
  |  difficulty     ->  "introductory" / "intermediate" /     |
  |                     "advanced"                            |
  |                                                           |
  |  Output -> .enrich_results.json                           |
  +-----------------------------------------------------------+
          |
          |  python run.py enrich-write
          v
  +-----------------------------------------------------------+
  |  WRITE PHASE                                              |
  |                                                           |
  |  UPDATE LanceDB SET chunk_context=?, topic_tags=?, ...    |
  |  WHERE chunk_id = ?                                       |
  |  Archive -> .enrich_results.json.done                     |
  +-----------------------------------------------------------+
          |
          v
  Enriched chunks improve:
    BM25 hits      -> key_concepts add exact-match signal
    LLM answers    -> chunk_context prepended to each result
    Filtering      -> topic_tags enable domain-specific search
    Targeting      -> difficulty enables audience-aware retrieval
```

---

## Directory Structure

```
Ultmate_Rag_v1/
|
+-- rag_v2/                        # Core pipeline package
|   +-- run.py                     # CLI entry point (all commands)
|   +-- config.py                  # Centralized hyperparameters
|   +-- ingest.py                  # Multi-source ingestion + embedding
|   +-- retrieve.py                # SOTA hybrid retrieval + reranking
|   +-- enrich.py                  # Claude-powered AI enrichment
|   +-- __init__.py
|   |
|   +-- extractors/                # Modular content extractors
|       +-- base.py                # ExtractedDoc dataclass contract
|       +-- pdf.py                 # PyMuPDF page extraction
|       +-- article.py             # Firecrawl + urllib web scraping
|       +-- notion.py              # Notion API + markdown parsing
|       +-- social.py              # Twitter / Reddit / generic social
|       +-- __init__.py
|
+-- FinBooks/                      # Drop PDFs here         [gitignored]
+-- FinArticles/                   # Web article .md files  [gitignored]
+-- FinNotion/                     # Notion export .md files [gitignored]
+-- FinSocial/                     # Social media .md files [gitignored]
|
+-- .lancedb_v2/                   # Vector store           [gitignored]
|   +-- finbooks_v2.lance/         # LanceDB table (Arrow columnar)
|   +-- bm25s_index/               # bm25s keyword index directory
|   |   +-- params.index.json
|   |   +-- vocab.index.json
|   |   +-- chunk_ids.pkl
|   +-- sparse_index.npz           # scipy CSR (N x 250002)
|
+-- requirements.txt
+-- .env.example
+-- .gitignore
+-- README.md
```

---

## Quick Start

### 1. Clone and install

```bash
git clone https://github.com/SriramKintada/Ultmate_Rag_v1.git
cd Ultmate_Rag_v1
pip install -r requirements.txt
```

### 2. Configure environment

```bash
cp .env.example .env
# Edit .env and add your ANTHROPIC_API_KEY
export $(cat .env | xargs)
```

### 3. Create content folders and add your content

```bash
mkdir -p FinBooks FinArticles FinNotion FinSocial
# Drop PDFs into FinBooks/
```

### 4. Ingest

```bash
# Index everything in all 4 folders:
python rag_v2/run.py ingest

# Or add one file/URL at a time:
python rag_v2/run.py add "https://arxiv.org/abs/2301.07686"
python rag_v2/run.py add "FinBooks/my_paper.pdf"
```

### 5. Query

```bash
# Direct query:
python rag_v2/run.py query "how does volatility targeting improve Sharpe ratio"

# Interactive REPL:
python rag_v2/run.py
```

### 6. Check index stats

```bash
python rag_v2/run.py stats
```

### 7. Run AI enrichment (optional but powerful)

```bash
python rag_v2/run.py enrich-status          # see what needs enriching
python rag_v2/run.py enrich-scan --batch 15 # write batch to queue file
# Claude reads .enrich_queue.json, writes .enrich_results.json
python rag_v2/run.py enrich-write           # apply results to LanceDB
```

---

## Content Sources

| Folder | Content Type | How to Ingest |
|--------|-------------|---------------|
| `FinBooks/` | Academic PDFs | Drop file -> `python run.py ingest` |
| `FinArticles/` | Web articles | `python run.py add "<url>"` |
| `FinNotion/` | Notion pages | Export .md from Notion UI -> drop -> `ingest`, or `run.py add "<notion-url>"` |
| `FinSocial/` | Twitter / Reddit | `run.py add "<twitter-or-reddit-url>"` |

### Extractor Details

**PDF (`extractors/pdf.py`)**
- Uses PyMuPDF (`fitz`) — handles multi-column, footnotes, academic formatting
- Extracts 1 section per page (filtered to pages with >50 chars)
- Normalizes whitespace, collapses excessive newlines

**Article (`extractors/article.py`)**
- Primary: `firecrawl` CLI with `--only-main-content` flag
- Fallback: `urllib` + custom `HTMLParser` subclass (extracts `p`, `h1-h6`, `li`)
- Sections split on H2/H3 headers, fallback to grouped paragraphs (5 per section)
- Source name: URL condensed to `domain.com/slug`

**Notion (`extractors/notion.py`)**
- File mode: Export .md from Notion -> smart H1/H2/`---` divider splitting
- URL mode: Official Notion API (if `NOTION_API_KEY` set), else firecrawl

**Social (`extractors/social.py`)**
- **Twitter/X**: firecrawl with 4s JS wait -> single thread section
- **Reddit**: Public `.json` API -> post body + top comments (score > 10, >= 15 words)
- **LinkedIn, Substack, other**: delegates to ArticleExtractor, tagged `content_type="social"`

---

## Configuration Reference

All parameters are in `rag_v2/config.py`:

```python
# Models
EMBED_MODEL  = "BAAI/bge-m3"                          # 568M params
RERANK_MODEL = "tomaarsen/Qwen3-Reranker-0.6B-seq-cls"

# Dimensions
EMBED_DIM   = 1024     # BGE-M3 dense vector
SPARSE_DIM  = 250002   # XLM-RoBERTa vocab (lexical sparse)
MAX_TOKENS  = 8192     # BGE-M3 context window

# Chunking
CHUNK_SIZE    = 768    # words
CHUNK_OVERLAP = 128    # words
MIN_CHUNK     = 40     # words (discard shorter)

# Retrieval
INITIAL_K = 50         # candidates per retrieval leg
RERANK_K  = 15         # top-N fed to reranker
FINAL_K   = 10         # final results returned
RRF_K     = 60         # RRF smoothing constant

# Fusion weights (must sum to 1.0)
ALPHA_DENSE  = 0.45    # dense semantic search weight
ALPHA_SPARSE = 0.30    # BGE-M3 lexical sparse weight
ALPHA_BM25   = 0.25    # BM25 keyword weight

# Query expansion (PRF)
EXPANSION_K      = 3    # docs to mine for expansion terms
EXPANSION_TERMS  = 8    # terms to append to query
ENABLE_EXPANSION = True
```

---

## Database Schema

**LanceDB table: `finbooks_v2`**

### Core Columns

| Column | Type | Description |
|--------|------|-------------|
| `chunk_id` | VARCHAR | MD5(`source::page::idx`) — deterministic, dedup-safe |
| `text` | VARCHAR | Raw chunk text |
| `source` | VARCHAR | Display name (`"paper.pdf"` or `"arxiv.org/2301.07686"`) |
| `page` | INT | 1-based for PDFs, 0-based for web |
| `word_count` | INT | Words in chunk |
| `vector` | FLOAT32[1024] | BGE-M3 dense embedding |
| `sparse_vector` | VARCHAR | JSON `{"token_id": weight, ...}` |
| `content_type` | VARCHAR | `"pdf"` / `"article"` / `"notion"` / `"social"` |
| `url` | VARCHAR | Full URL, or `""` for local files |

### Enrichment Columns (populated by `enrich.py`)

| Column | Type | Description |
|--------|------|-------------|
| `chunk_context` | VARCHAR (nullable) | 1-2 sentences placing chunk in its document |
| `topic_tags` | VARCHAR (nullable) | JSON list: `["momentum", "volatility_targeting"]` |
| `key_concepts` | VARCHAR (nullable) | JSON list: `["GARCH(1,1)", "Sharpe ratio"]` |
| `doc_summary` | VARCHAR (nullable) | 4-5 sentence source document summary |
| `difficulty` | VARCHAR (nullable) | `"introductory"` / `"intermediate"` / `"advanced"` |

### Companion Indexes

| Index | Location | Purpose |
|-------|----------|---------|
| LanceDB ANN | auto-managed | Dense float32[1024] similarity |
| scipy CSR | `.lancedb_v2/sparse_index.npz` | BGE-M3 lexical dot-product (N x 250002) |
| bm25s dir | `.lancedb_v2/bm25s_index/` | Robertson BM25 keyword search |

---

## CLI Reference

```
python rag_v2/run.py [command] [options]

  (no args)                  Interactive REPL mode
  ingest                     Incremental index of all 4 content folders
  ingest --force             Drop and rebuild index from scratch
  add <path|url>             Ingest a single file or URL immediately
  query "<question>"         Hybrid retrieve + rerank, print top-10 results
  stats                      Index statistics (chunk counts, sources, types)
  enrich-status              Progress bars for each enrichment column
  enrich-scan                Write .enrich_queue.json for Claude to process
    --type chunks|docs       chunks (default) or document-level summaries
    --batch N                Batch size (default: 15)
  enrich-write               Apply .enrich_results.json to LanceDB
```

---

## Hardware Requirements

| Component | VRAM | Notes |
|-----------|------|-------|
| `BAAI/bge-m3` | ~2.3 GB | FP16, loaded once at first ingest/query |
| `Qwen3-Reranker-0.6B` | ~1.2 GB | FP16, loaded on first query |
| **Total** | **~3.5 GB** | Fits on RTX 3050 4GB with headroom |

Both models load in **FP16**. CPU fallback works but is ~10-50x slower for embedding.

**Tested on:** RTX 3050 4GB VRAM, 32 GB RAM, Windows 11 (MSYS2/bash)

---

## Key Design Decisions

| Decision | Rationale |
|----------|-----------|
| **BGE-M3 over alternatives** | Unique: produces dense + sparse + multi-vector in one forward pass. No need for a separate SPLADE or sparse model. |
| **3-leg RRF (not 2-leg)** | BGE-M3 sparse and BM25 are complementary — neural sparse misses rare exact-match tokens that Robertson BM25 catches. |
| **Weighted RRF (not uniform)** | Dense semantic search is the strongest signal for finance queries; sparse/BM25 support rather than compete equally. |
| **Qwen3-Reranker-0.6B** | +8.8 MTEB points over bge-reranker-v2-m3; seq-cls variant is 3x faster than generative rerankers at inference. |
| **Word-level chunking** | Academic finance papers have long compound sentences; word-boundary chunking with overlap preserves more context than sentence splitting. |
| **768/128 chunk/overlap** | Sweet spot for BGE-M3 dense retrieval quality; 128-word overlap ensures context continuity across boundaries. |
| **LanceDB over Pinecone/Weaviate** | Fully local, embedded, Arrow-backed, persistent, zero cloud cost. No API keys needed for the vector store. |
| **PyMuPDF over pypdf** | 5-10x better extraction quality on academic PDFs: handles multi-column layouts, mathematical notation, footnotes. |
| **bm25s over rank_bm25** | 100-500x faster retrieval; memory-efficient directory-based index; identical Robertson BM25 scoring formula. |
| **Enrichment as separate phase** | Claude can see full document context and produce higher-quality enrichments. Human review is possible before applying. |
| **Deterministic chunk IDs** | MD5(source::page::idx) prevents duplicate chunks on re-ingest without a full dedup scan. |

---

## Finance Topic Taxonomy

The enrichment pipeline uses this extensible taxonomy for `topic_tags`:

```
momentum              mean_reversion          statistical_arbitrage
pairs_trading         factor_investing        volatility_targeting
options_pricing       HFT                     machine_learning
market_microstructure portfolio_construction  risk_management
credit_risk           fixed_income            FX_strategies
commodities           crypto                  earnings_analysis
alternative_data      macro_strategies        carry_trade
equity_long_short     event_driven            distressed
convertible_arb       global_macro            CTA_trend
```

---

## Research Foundations

- **BGE-M3**: Chen et al. (2024) — *BGE M3-Embedding: Multi-Lingual, Multi-Functionality, Multi-Granularity Text Embeddings Through Self-Knowledge Distillation*
- **Weighted RRF**: Cormack et al. (2009) — *Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods*
- **Contextual Retrieval**: Anthropic (2024) — *Contextual Retrieval* (49-67% retrieval failure reduction via chunk-level context)
- **Pseudo-Relevance Feedback**: Rocchio (1971), extended for dense retrieval settings
- **Qwen3-Reranker**: Qwen Team (2025) — cross-encoder reranking with instruction tuning at 0.6B scale

---

*Built for financial research. Runs fully locally. No cloud required.*
