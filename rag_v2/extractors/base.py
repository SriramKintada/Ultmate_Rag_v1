"""
FinRAG v2 — Base extractor contract.

ExtractedDoc is the single normalized output that every extractor must return.
The ingest pipeline only knows about ExtractedDoc — content-type logic lives
entirely inside the extractor modules.
"""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ExtractedDoc:
    """
    Normalized output from any extractor.

    sections: list of page/section dicts, each containing:
        - text (str)         : the raw text of this section
        - section_idx (int)  : 1-based page number (PDFs) or 0-based section
                               index (web). Maps directly to the 'page' column
                               in LanceDB — never null.
        - title (str|None)   : section heading if available (unused by pipeline,
                               kept for future display/filtering use)

    source:       Human-readable display name stored in LanceDB 'source' column.
                  PDFs  → filename, e.g. "Strategies.pdf"
                  Web   → "domain.com/slug", e.g. "arxiv.org/2301.07686"

    url:          Full URL for web sources, empty string "" for local files.

    content_type: One of "pdf" | "article" | "notion" | "social"

    metadata:     Extractor-specific extras (not stored in LanceDB, used for
                  logging/debugging only).
    """

    sections: list[dict]
    source: str
    url: str
    content_type: str
    metadata: dict = field(default_factory=dict)

    def __post_init__(self):
        assert self.content_type in ("pdf", "article", "notion", "social"), (
            f"Invalid content_type: {self.content_type!r}"
        )
        for s in self.sections:
            assert "text" in s and "section_idx" in s, (
                f"Section missing required keys: {s.keys()}"
            )
