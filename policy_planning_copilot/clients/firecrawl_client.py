"""
Firecrawl client wrapper for the deep research track.
deep_crawl() performs an async-compatible multi-step crawl and returns
token-efficient highlights extracted from each page.
"""

import asyncio
import os
from typing import Optional

import nest_asyncio
from dotenv import load_dotenv
from firecrawl import FirecrawlApp, V1ScrapeOptions
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

load_dotenv()

# Required for running Firecrawl's event loop inside Streamlit
nest_asyncio.apply()

_MAX_PAGES_DEFAULT = int(os.getenv("DEEP_TRACK_MAX_PAGES", "5"))


def _make_client() -> FirecrawlApp:
    api_key = os.getenv("FIRECRAWL_API_KEY")
    if not api_key:
        raise EnvironmentError("FIRECRAWL_API_KEY is not set. Check your .env file.")
    return FirecrawlApp(api_key=api_key)


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=2, min=2, max=30),
    retry=retry_if_exception_type(Exception),
    reraise=True,
)
def deep_crawl(seed_url: str, max_pages: int = _MAX_PAGES_DEFAULT) -> list[dict]:
    """
    Crawl seed_url and up to max_pages linked pages.

    Returns a list of dicts:
      { "url": str, "highlights": list[str] }

    Highlights are extracted as the most information-dense sentences per page,
    keeping token usage minimal for downstream Claude synthesis.
    """
    client = _make_client()

    crawl_result = client.v1.crawl_url(
        seed_url,
        limit=max_pages,
        scrape_options=V1ScrapeOptions(formats=["markdown"], only_main_content=True),
    )

    pages = []
    raw_pages = getattr(crawl_result, "data", []) or []

    for page in raw_pages:
        url = getattr(page, "url", "") or ""
        markdown = getattr(page, "markdown", "") or ""
        pages.append({
            "url": url,
            "highlights": _extract_highlights(markdown, max_sentences=6),
        })

    return pages


def _extract_highlights(markdown: str, max_sentences: int = 6) -> list[str]:
    """
    Extract the most information-dense sentences from markdown text.
    Prioritises sentences with numbers, percentages, and technical terms.
    Falls back to first N sentences if scoring is inconclusive.
    """
    if not markdown:
        return []

    import re

    # Split into sentences (rough heuristic; sufficient for highlights)
    sentences = re.split(r"(?<=[.!?])\s+", markdown.strip())
    sentences = [s.strip() for s in sentences if len(s.strip()) > 40]

    # Score sentences by information density
    def score(s: str) -> int:
        s_lower = s.lower()
        points = 0
        points += len(re.findall(r"\d+\.?\d*\s*%", s))          # percentages
        points += len(re.findall(r"\d+\.?\d*\s*(kwh|mld|mgd|m³|km²|billion|million)", s_lower))
        points += 2 if any(k in s_lower for k in ["trade-off", "conflict", "risk", "constraint"]) else 0
        points += 1 if any(k in s_lower for k in ["however", "despite", "although", "but"]) else 0
        return points

    ranked = sorted(sentences, key=score, reverse=True)
    return ranked[:max_sentences]
