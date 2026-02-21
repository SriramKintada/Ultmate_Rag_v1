"""
FinRAG v2 — Content Extractors

Each extractor converts a source (file path or URL) into an ExtractedDoc,
which the main ingest pipeline then chunks, embeds, and stores uniformly.

Supported types:
  pdf     — PyMuPDF-based PDF extraction
  article — Firecrawl web scraping (any URL)
  notion  — Notion exported .md files or Notion page URLs
  social  — Twitter/X threads, Reddit posts, generic social URLs
"""

from .base import ExtractedDoc
from .pdf import extract_pdf
from .article import extract_article
from .notion import extract_notion_file, extract_notion_url
from .social import extract_social

__all__ = [
    "ExtractedDoc",
    "extract_pdf",
    "extract_article",
    "extract_notion_file",
    "extract_notion_url",
    "extract_social",
]
