"""
FinRAG v2 Configuration — SOTA Pipeline

Upgrades (Feb 2026):
  - BGE-M3 dense + sparse (lexical weights) dual-vector retrieval
  - bm25s (100-500x faster than rank_bm25)
  - Qwen3-Reranker-0.6B (+8.8 MTEB pts over bge-reranker-v2-m3)
  - Weighted RRF fusion (3-leg: dense + sparse + bm25)
  - Query expansion via pseudo-relevance feedback
"""
from pathlib import Path

# ── Paths ──────────────────────────────────────────────────────────────────
ROOT         = Path(__file__).parent.parent
BOOKS_DIR    = ROOT / "FinBooks"        # PDFs (existing)
ARTICLES_DIR = ROOT / "FinArticles"    # Web article .md files
NOTION_DIR   = ROOT / "FinNotion"      # Notion export .md files
SOCIAL_DIR   = ROOT / "FinSocial"      # Social media .md files
LANCE_DIR    = ROOT / ".lancedb_v2"
STRATS_DIR   = ROOT / "strategies"
BM25_DIR     = ROOT / ".lancedb_v2" / "bm25s_index"   # bm25s directory index
BM25_PATH    = ROOT / ".lancedb_v2" / "bm25_index.pkl" # legacy (kept for migration)
SPARSE_PATH  = ROOT / ".lancedb_v2" / "sparse_index.npz"  # scipy CSR matrix

# ── Content Types ──────────────────────────────────────────────────────────
CONTENT_TYPES        = ("pdf", "article", "notion", "social")
WATCHER_SETTLE_DELAY = 2   # seconds to wait after file creation (OneDrive sync)

# ── Embedding Model ────────────────────────────────────────────────────────
# BAAI/bge-m3: 568M params, 1024-dim, 8192 max tokens, MIT license
# Supports dense + sparse (lexical) + multi-vector in ONE model
EMBED_MODEL  = "BAAI/bge-m3"
EMBED_DIM    = 1024
MAX_TOKENS   = 8192
SPARSE_DIM   = 250002   # XLM-RoBERTa vocab size (BGE-M3 sparse)

# ── Reranker ───────────────────────────────────────────────────────────────
# Qwen3-Reranker-0.6B: seq-cls variant for sentence-transformers CrossEncoder
# +8.8 MTEB points over bge-reranker-v2-m3, ~1.2GB FP16
RERANK_MODEL = "tomaarsen/Qwen3-Reranker-0.6B-seq-cls"

# ── Chunking ───────────────────────────────────────────────────────────────
CHUNK_SIZE     = 768    # words (sweet spot for dense academic text)
CHUNK_OVERLAP  = 128    # words overlap
MIN_CHUNK      = 40     # skip chunks smaller than this (words)

# ── Retrieval ──────────────────────────────────────────────────────────────
INITIAL_K    = 50       # retrieve top-50 candidates per leg
RERANK_K     = 15       # rerank down to top-15
FINAL_K      = 10       # present top-10 to the LLM

# ── Weighted RRF Fusion ──────────────────────────────────────────────────
RRF_K         = 60      # RRF smoothing constant (standard)
ALPHA_DENSE   = 0.45    # weight for dense vector leg
ALPHA_SPARSE  = 0.30    # weight for BGE-M3 sparse leg
ALPHA_BM25    = 0.25    # weight for bm25s keyword leg

# ── Query Expansion ──────────────────────────────────────────────────────
EXPANSION_K       = 3   # top-K docs for pseudo-relevance feedback
EXPANSION_TERMS   = 8   # number of expansion terms to add
ENABLE_EXPANSION  = True

# ── LanceDB table name ────────────────────────────────────────────────────
TABLE_NAME   = "finbooks_v2"
