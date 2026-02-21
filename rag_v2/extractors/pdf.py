"""
FinRAG v2 — PDF Extractor

Uses PyMuPDF (fitz) for high-quality extraction — handles tables, math,
two-column layouts, and complex formatting far better than pypdf.

section_idx = 1-based page number (backward compatible with existing 7,618
chunks already indexed with 1-based pages).
"""

import re
from pathlib import Path

import fitz  # PyMuPDF

from .base import ExtractedDoc


def extract_pdf(pdf_path: Path) -> ExtractedDoc:
    """
    Extract text from a PDF file, one section per page.

    Args:
        pdf_path: Path to the PDF file.

    Returns:
        ExtractedDoc with one section per non-empty page.
        section_idx = 1-based page number.
        source = pdf_path.name (e.g. "Strategies.pdf")
    """
    try:
        doc = fitz.open(str(pdf_path))
    except Exception as e:
        print(f"  [WARN] Cannot open {pdf_path.name}: {e}")
        return ExtractedDoc(
            sections=[],
            source=pdf_path.name,
            url="",
            content_type="pdf",
            metadata={"error": str(e)},
        )

    sections = []
    total_pages = len(doc)

    for i, page in enumerate(doc):
        text = page.get_text("text").strip()
        if len(text) < 50:  # skip near-empty pages (headers, page numbers, etc.)
            continue

        # Clean up common PDF artifacts
        text = re.sub(r'\n{3,}', '\n\n', text)
        text = re.sub(r' {2,}', ' ', text)

        sections.append({
            "text": text,
            "section_idx": i + 1,   # 1-based, matches existing chunk_id scheme
            "title": None,
        })

    doc.close()

    return ExtractedDoc(
        sections=sections,
        source=pdf_path.name,
        url="",
        content_type="pdf",
        metadata={"total_pages": total_pages, "text_pages": len(sections)},
    )
