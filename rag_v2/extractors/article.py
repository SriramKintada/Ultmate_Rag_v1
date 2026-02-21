"""
FinRAG v2 — Web Article Extractor

Scrapes any web URL using the firecrawl CLI (already installed and
authenticated). Falls back to a basic urllib-based scraper if firecrawl
is unavailable or fails.

Output sections are split on markdown H2/H3 headers, or on paragraph
boundaries if no headers are present.
"""

import re
import subprocess
import urllib.request
from html.parser import HTMLParser
from urllib.parse import urlparse

from .base import ExtractedDoc


# ── Public API ─────────────────────────────────────────────────────────────

def extract_article(url: str) -> ExtractedDoc:
    """
    Scrape a web URL and return an ExtractedDoc.

    Strategy:
      1. Try firecrawl CLI  →  clean markdown output
      2. Fallback: urllib + basic HTML stripping

    section_idx = 0-based section number (header-delimited or paragraph-split).
    source = "domain.com/slug" (human-readable, fits LanceDB display).
    """
    print(f"  Scraping: {url}")

    markdown = _scrape_with_firecrawl(url)
    if not markdown:
        print("  [INFO] Firecrawl unavailable or empty — trying basic scraper")
        markdown = _scrape_basic(url)
    if not markdown:
        raise ValueError(f"Could not scrape any content from: {url}")

    sections = _split_into_sections(markdown)
    source = _url_to_source_name(url)

    print(f"  Scraped {len(sections)} sections from {source}")

    return ExtractedDoc(
        sections=sections,
        source=source,
        url=url,
        content_type="article",
        metadata={"char_count": len(markdown)},
    )


# ── Scrapers ───────────────────────────────────────────────────────────────

def _scrape_with_firecrawl(url: str, wait_ms: int = 0) -> str:
    """
    Call the firecrawl CLI and capture its markdown output.
    Uses --only-main-content to strip navigation, ads, footers.
    Tries common install locations on Windows.
    """
    import shutil, os

    # Locate the firecrawl executable (npm global install on Windows)
    fc = (
        shutil.which("firecrawl")
        or shutil.which("firecrawl", path=os.path.expandvars("%APPDATA%\\npm"))
        or os.path.expandvars("%APPDATA%\\npm\\firecrawl")
    )
    if not fc:
        return ""

    cmd = [fc, "scrape", url, "--only-main-content"]
    if wait_ms:
        cmd += ["--wait-for", str(wait_ms)]

    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=90,
            encoding="utf-8",
            errors="replace",
        )
        if result.returncode == 0:
            text = result.stdout.strip()
            if len(text) > 200:  # minimum viable content
                return text
    except subprocess.TimeoutExpired:
        print("  [WARN] Firecrawl timed out (90s)")
    except Exception as e:
        print(f"  [WARN] Firecrawl error: {e}")

    return ""


def _scrape_basic(url: str) -> str:
    """
    Minimal fallback scraper: urllib + strip HTML tags.
    Extracts text from <p>, <h1>-<h6>, <li> tags.
    """
    try:
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "FinRAG/2.0 (research corpus builder)"},
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            html = resp.read().decode("utf-8", errors="replace")
        return _html_to_text(html)
    except Exception as e:
        print(f"  [WARN] Basic scraper failed: {e}")
        return ""


class _TextExtractor(HTMLParser):
    """Extract visible text from block-level HTML elements."""

    BLOCK_TAGS = {"p", "h1", "h2", "h3", "h4", "h5", "h6", "li", "blockquote", "td"}
    SKIP_TAGS  = {"script", "style", "nav", "footer", "header"}

    def __init__(self):
        super().__init__()
        self.parts: list[str] = []
        self._current_tag = ""
        self._skip_depth = 0

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP_TAGS:
            self._skip_depth += 1
        self._current_tag = tag

    def handle_endtag(self, tag):
        if tag in self.SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1

    def handle_data(self, data):
        if self._skip_depth > 0:
            return
        text = data.strip()
        if text and self._current_tag in self.BLOCK_TAGS:
            self.parts.append(text)


def _html_to_text(html: str) -> str:
    parser = _TextExtractor()
    parser.feed(html)
    return "\n\n".join(parser.parts)


# ── Section Splitting ──────────────────────────────────────────────────────

def _split_into_sections(markdown: str) -> list[dict]:
    """
    Split markdown into sections delimited by H2/H3 headers (## / ###).

    If no headers exist, fall back to splitting on double-newlines (paragraphs),
    grouping every 5 paragraphs into one section to keep section sizes sane.

    Returns list of {"text": str, "section_idx": int, "title": str|None}
    """
    # Try header-based splitting first
    header_pattern = re.compile(r'^(#{2,3})\s+(.+)$', re.MULTILINE)
    matches = list(header_pattern.finditer(markdown))

    if matches:
        sections = []
        for i, match in enumerate(matches):
            start = match.start()
            end = matches[i + 1].start() if i + 1 < len(matches) else len(markdown)
            body = markdown[start:end].strip()
            if len(body.split()) >= 20:  # skip near-empty sections
                sections.append({
                    "text": body,
                    "section_idx": i,
                    "title": match.group(2).strip(),
                })

        # Prepend any content before the first header as section -1 → remap to 0
        preamble = markdown[:matches[0].start()].strip() if matches else ""
        if preamble and len(preamble.split()) >= 20:
            sections.insert(0, {
                "text": preamble,
                "section_idx": -1,
                "title": None,
            })

        # Re-index so section_idx is always 0-based and monotonically increasing
        for idx, s in enumerate(sections):
            s["section_idx"] = idx

        return sections

    # Fallback: paragraph-based splitting (group 5 paragraphs per section)
    paragraphs = [p.strip() for p in re.split(r'\n{2,}', markdown) if p.strip()]
    GROUP_SIZE = 5
    sections = []
    for i in range(0, len(paragraphs), GROUP_SIZE):
        group = "\n\n".join(paragraphs[i:i + GROUP_SIZE])
        sections.append({
            "text": group,
            "section_idx": i // GROUP_SIZE,
            "title": None,
        })

    return sections


# ── URL Helpers ────────────────────────────────────────────────────────────

def _url_to_source_name(url: str, max_slug_len: int = 60) -> str:
    """
    Convert a URL to a short, readable display name for the 'source' field.

    Examples:
      https://arxiv.org/abs/2301.07686        → arxiv.org/2301.07686
      https://bloomberg.com/news/2025/article  → bloomberg.com/article
      https://example.com/                     → example.com
    """
    try:
        parsed = urlparse(url)
        domain = parsed.netloc.lstrip("www.")
        # Take the last meaningful path segment
        path_parts = [p for p in parsed.path.split("/") if p]
        slug = path_parts[-1][:max_slug_len] if path_parts else ""
        return f"{domain}/{slug}" if slug else domain
    except Exception:
        return url[:80]
