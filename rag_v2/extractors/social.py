"""
FinRAG v2 — Social Media Extractor

Supports:
  - Twitter/X threads (firecrawl with JS rendering)
  - Reddit posts + top comments (public JSON API, no auth required)
  - Generic social URLs (LinkedIn, Substack, etc.) → delegates to article extractor

URL patterns drive dispatch — no manual content_type specification needed.
"""

import json
import re
import urllib.request
from urllib.parse import urlparse

from .base import ExtractedDoc
from .article import _scrape_with_firecrawl, _split_into_sections, _url_to_source_name


# ── URL Patterns ───────────────────────────────────────────────────────────

TWITTER_PATTERN = re.compile(
    r'https?://(twitter\.com|x\.com)/\w+/status/(\d+)', re.IGNORECASE
)
REDDIT_PATTERN = re.compile(
    r'https?://(www\.)?reddit\.com/r/\w+/comments/\w+', re.IGNORECASE
)


# ── Public API ─────────────────────────────────────────────────────────────

def extract_social(url: str) -> ExtractedDoc:
    """
    Auto-detect social platform from URL and call the right extractor.

    Dispatch:
      twitter.com / x.com  → _extract_twitter()
      reddit.com           → _extract_reddit()
      other                → extract_article() with content_type='social'
    """
    if TWITTER_PATTERN.match(url):
        return _extract_twitter(url)
    elif REDDIT_PATTERN.match(url):
        return _extract_reddit(url)
    else:
        # Generic: LinkedIn, Substack, etc. — treat as article with social type
        from .article import extract_article
        doc = extract_article(url)
        doc.content_type = "social"
        return doc


# ── Twitter/X ──────────────────────────────────────────────────────────────

def _extract_twitter(url: str) -> ExtractedDoc:
    """
    Extract a Twitter/X thread using firecrawl with JS rendering wait.

    Twitter is heavily JS-rendered, so a 4-second wait is needed before
    scraping. The entire thread is treated as a single section.

    source format: "x.com/@username-<tweet_id>"
    """
    match = TWITTER_PATTERN.match(url)
    tweet_id = match.group(2) if match else "unknown"

    # Extract username from URL: https://x.com/<username>/status/<id>
    parts = urlparse(url).path.strip("/").split("/")
    username = parts[0] if parts else "unknown"

    print(f"  Scraping Twitter/X thread: @{username} / {tweet_id}")

    markdown = _scrape_with_firecrawl(url, wait_ms=4000)
    if not markdown:
        raise ValueError(f"Could not scrape Twitter/X URL (may require login): {url}")

    source = f"x.com/{username}-{tweet_id}"

    return ExtractedDoc(
        sections=[{
            "text": markdown,
            "section_idx": 0,
            "title": f"Thread by @{username}",
        }],
        source=source,
        url=url,
        content_type="social",
        metadata={"platform": "twitter", "tweet_id": tweet_id, "username": username},
    )


# ── Reddit ─────────────────────────────────────────────────────────────────

def _extract_reddit(url: str) -> ExtractedDoc:
    """
    Extract a Reddit post + top comments using Reddit's public JSON API.

    No API key required. Append '.json' to any Reddit post URL for structured data.
    Sections:
      0: Post title + body text
      1+: Top comments with score > 10 (up to 20 comments)

    source format: "reddit.com/r/<subreddit>/<post_id>"
    """
    # Normalize URL: strip query params, ensure no trailing slash before .json
    base_url = url.split("?")[0].rstrip("/")
    json_url = base_url + ".json?limit=25&sort=top"

    print(f"  Fetching Reddit JSON: {json_url}")

    try:
        req = urllib.request.Request(
            json_url,
            headers={"User-Agent": "FinRAG/2.0 (research corpus; contact: local)"},
        )
        with urllib.request.urlopen(req, timeout=20) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except Exception as e:
        print(f"  [WARN] Reddit JSON API failed ({e}) — falling back to firecrawl scraping")
        from .article import extract_article
        doc = extract_article(url)
        doc.content_type = "social"
        return doc

    # Reddit JSON structure: [post_listing, comments_listing]
    try:
        post_data    = data[0]["data"]["children"][0]["data"]
        comment_list = data[1]["data"]["children"]
    except (KeyError, IndexError) as e:
        raise ValueError(f"Unexpected Reddit JSON structure: {e}")

    sections = []

    # Section 0: Post title + selftext body
    title    = post_data.get("title", "")
    selftext = post_data.get("selftext", "").strip()
    post_text = f"**{title}**\n\n{selftext}" if selftext else f"**{title}**"

    sections.append({
        "text": post_text,
        "section_idx": 0,
        "title": title,
    })

    # Sections 1+: Top comments (score > 10, not deleted/removed)
    section_idx = 1
    for comment in comment_list[:25]:
        c = comment.get("data", {})
        body  = c.get("body", "")
        score = c.get("score", 0)

        if (
            body
            and body not in ("[deleted]", "[removed]")
            and score > 10
            and len(body.split()) >= 15  # skip one-liners
        ):
            author = c.get("author", "unknown")
            sections.append({
                "text": f"[u/{author} | score: {score}]\n\n{body}",
                "section_idx": section_idx,
                "title": None,
            })
            section_idx += 1

    subreddit = post_data.get("subreddit", "unknown")
    post_id   = post_data.get("id", "")
    source    = f"reddit.com/r/{subreddit}/{post_id}"

    print(f"  Extracted {len(sections)} sections from r/{subreddit}")

    return ExtractedDoc(
        sections=sections,
        source=source,
        url=url,
        content_type="social",
        metadata={
            "platform": "reddit",
            "subreddit": subreddit,
            "post_score": post_data.get("score", 0),
            "num_comments": post_data.get("num_comments", 0),
        },
    )
