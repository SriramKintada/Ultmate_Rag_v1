"""
FinRAG v2 — Notion Extractor

Two modes:

1. File mode (recommended):
   Export your Notion page as Markdown & CSV from Notion's UI:
     Share → Export → Markdown & CSV → Export
   Drop the .md file into FUND/FinNotion/ and run:
     python run.py add "FUND/FinNotion/My Notes.md"

2. URL mode:
   Pass a Notion page URL directly.
   - If NOTION_API_KEY is set in environment → uses notion-client library
     (install: pip install notion-client)
   - If not set → falls back to firecrawl scraping (works for public pages)

Notion markdown uses H1/H2/H3 headers and --- dividers for structure.
"""

import os
import re
from pathlib import Path

from .base import ExtractedDoc
from .article import _split_into_sections, _url_to_source_name


# ── Public API ─────────────────────────────────────────────────────────────

def extract_notion_file(md_path: Path) -> ExtractedDoc:
    """
    Parse a Notion-exported Markdown file.

    Args:
        md_path: Path to the exported .md file.

    Returns:
        ExtractedDoc with sections split on H1/H2 headers and --- dividers.
        source = md_path.name (e.g. "Risk Management Notes.md")
    """
    try:
        text = md_path.read_text(encoding="utf-8")
    except Exception as e:
        raise ValueError(f"Cannot read Notion file {md_path}: {e}")

    # Notion exports sometimes include a YAML frontmatter block — strip it
    if text.startswith("---"):
        end = text.find("---", 3)
        if end != -1:
            text = text[end + 3:].strip()

    sections = _split_notion_markdown(text)

    print(f"  Parsed {len(sections)} sections from {md_path.name}")

    return ExtractedDoc(
        sections=sections,
        source=md_path.name,
        url="",
        content_type="notion",
        metadata={"filename": md_path.name, "char_count": len(text)},
    )


def extract_notion_url(url: str) -> ExtractedDoc:
    """
    Fetch a Notion page by URL.

    If NOTION_API_KEY environment variable is set, uses the official Notion API
    (requires notion-client: pip install notion-client).

    Otherwise falls back to firecrawl scraping (works for public Notion pages).

    Args:
        url: Notion page URL, e.g. https://notion.so/workspace/Page-title-<id>

    Returns:
        ExtractedDoc with content_type="notion"
    """
    api_key = os.environ.get("NOTION_API_KEY", "").strip()

    if api_key:
        return _fetch_via_notion_api(url, api_key)
    else:
        print("  [INFO] NOTION_API_KEY not set — using firecrawl scraping")
        from .article import extract_article
        doc = extract_article(url)
        doc.content_type = "notion"
        return doc


# ── Notion Markdown Parser ─────────────────────────────────────────────────

def _split_notion_markdown(text: str) -> list[dict]:
    """
    Split Notion-exported markdown into sections.

    Notion exports use:
      # Title     → H1 (usually the page title — treat as preamble)
      ## Section  → H2 (main sections)
      ### Sub     → H3 (subsections)
      ---         → Horizontal divider (section break)

    Strategy: split on H1/H2 or '---' dividers, preserve H3 within sections.
    Falls back to _split_into_sections() (paragraph grouping) if no structure found.
    """
    # Normalize dividers to a consistent marker
    text = re.sub(r'\n---+\n', '\n\n<!-- DIVIDER -->\n\n', text)

    # Split on H1/H2 headers or dividers
    split_pattern = re.compile(
        r'^(#{1,2}\s+.+$|<!-- DIVIDER -->)',
        re.MULTILINE,
    )
    matches = list(split_pattern.finditer(text))

    if not matches:
        # No structural headers — fall back to paragraph grouping
        return _split_into_sections(text)

    sections = []

    # Content before first header
    preamble = text[:matches[0].start()].strip()
    if preamble and len(preamble.split()) >= 10:
        sections.append({
            "text": preamble,
            "section_idx": 0,
            "title": None,
        })

    for i, match in enumerate(matches):
        start = match.start()
        end   = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body  = text[start:end].strip()

        # Skip divider markers
        if body == "<!-- DIVIDER -->":
            continue

        # Extract header text as title
        header_match = re.match(r'^#{1,2}\s+(.+)$', body, re.MULTILINE)
        title = header_match.group(1).strip() if header_match else None

        if len(body.split()) >= 10:
            sections.append({
                "text": body,
                "section_idx": len(sections),
                "title": title,
            })

    # Re-index to ensure 0-based monotonically increasing section_idx
    for idx, s in enumerate(sections):
        s["section_idx"] = idx

    return sections


# ── Notion API (optional) ─────────────────────────────────────────────────

def _fetch_via_notion_api(url: str, api_key: str) -> ExtractedDoc:
    """
    Fetch a Notion page using the official Notion API.
    Requires: pip install notion-client

    Extracts the page_id from the URL and fetches all blocks recursively.
    """
    try:
        from notion_client import Client
    except ImportError:
        raise ImportError(
            "Notion API mode requires notion-client.\n"
            "Install: pip install notion-client\n"
            "Or unset NOTION_API_KEY to use firecrawl scraping instead."
        )

    client = Client(auth=api_key)

    # Extract page ID from URL
    # Format: https://notion.so/workspace/Title-<32-char-hex-id>
    #      or https://notion.so/<32-char-hex-id>
    page_id = _extract_notion_page_id(url)
    if not page_id:
        raise ValueError(
            f"Cannot extract Notion page ID from URL: {url}\n"
            "Expected format: https://notion.so/.../<title>-<32-hex-chars>"
        )

    # Fetch page metadata
    page = client.pages.retrieve(page_id=page_id)
    title = _get_page_title(page)

    # Fetch all blocks
    blocks = _get_all_blocks(client, page_id)
    text = _blocks_to_text(blocks)

    sections = _split_notion_markdown(text)
    source = f"notion.so/{title[:50]}" if title else _url_to_source_name(url)

    return ExtractedDoc(
        sections=sections,
        source=source,
        url=url,
        content_type="notion",
        metadata={"page_id": page_id, "title": title},
    )


def _extract_notion_page_id(url: str) -> str:
    """Extract the 32-character page ID from a Notion URL."""
    # IDs appear as 32 hex chars, optionally hyphenated
    match = re.search(r'([0-9a-f]{32})', url.replace("-", ""))
    return match.group(1) if match else ""


def _get_page_title(page: dict) -> str:
    """Extract the plain-text title from a Notion page object."""
    try:
        props = page.get("properties", {})
        # Title can be under 'title', 'Name', or other property names
        for prop in props.values():
            if prop.get("type") == "title":
                rich_texts = prop.get("title", [])
                return "".join(rt.get("plain_text", "") for rt in rich_texts)
    except Exception:
        pass
    return "Untitled"


def _get_all_blocks(client, block_id: str) -> list[dict]:
    """Recursively fetch all blocks for a Notion page."""
    blocks = []
    cursor = None
    while True:
        kwargs = {"block_id": block_id, "page_size": 100}
        if cursor:
            kwargs["start_cursor"] = cursor
        response = client.blocks.children.list(**kwargs)
        blocks.extend(response.get("results", []))
        if not response.get("has_more"):
            break
        cursor = response.get("next_cursor")
    return blocks


def _blocks_to_text(blocks: list[dict]) -> str:
    """Convert Notion block objects to plain markdown text."""
    lines = []
    for block in blocks:
        btype = block.get("type", "")
        content = block.get(btype, {})
        rich_texts = content.get("rich_text", [])
        plain = "".join(rt.get("plain_text", "") for rt in rich_texts)

        if btype == "heading_1":
            lines.append(f"# {plain}")
        elif btype == "heading_2":
            lines.append(f"## {plain}")
        elif btype == "heading_3":
            lines.append(f"### {plain}")
        elif btype == "paragraph":
            if plain:
                lines.append(plain)
        elif btype == "bulleted_list_item":
            lines.append(f"- {plain}")
        elif btype == "numbered_list_item":
            lines.append(f"1. {plain}")
        elif btype == "quote":
            lines.append(f"> {plain}")
        elif btype == "code":
            lang = content.get("language", "")
            lines.append(f"```{lang}\n{plain}\n```")
        elif btype == "divider":
            lines.append("---")
        elif btype in ("callout", "toggle"):
            if plain:
                lines.append(plain)
        # Skip unsupported types (images, embeds, etc.) silently

    return "\n\n".join(lines)
