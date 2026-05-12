import re

from policy_planning_copilot.schemas.graph_state import ResearchState
from policy_planning_copilot.clients import exa_client, firecrawl_client

_URL_RE = re.compile(r"https?://\S+")


async def firecrawl_seed(state: ResearchState) -> dict:
    """
    Identify the seed URL for deep crawling.
    Uses Exa to find the most relevant page, then hands the URL to Firecrawl.
    Returns crawl_urls for the next node.
    """
    # Use Exa to find a high-quality seed URL
    search_results = exa_client.neural_search(state["raw_query"], num_results=1)
    if not search_results:
        return {"crawl_urls": []}

    seed_url = search_results[0].get("url", "")
    if not seed_url:
        return {"crawl_urls": []}

    return {"crawl_urls": [seed_url]}


async def extract_highlights(state: ResearchState) -> dict:
    """
    Crawl each seed URL and collect token-efficient highlights.
    Returns crawl_highlights — flat list of highlight strings.
    """
    urls = state.get("crawl_urls", [])
    if not urls:
        return {"crawl_highlights": [], "exa_raw_results": []}

    all_pages = []
    for url in urls:
        pages = firecrawl_client.deep_crawl(url)
        all_pages.extend(pages)

    # Flatten highlights and keep page URL metadata for synthesis
    highlights = []
    page_refs = []
    for page in all_pages:
        page_url = page.get("url", "")
        for h in page.get("highlights", []):
            highlights.append(h)
        page_refs.append({"url": page_url, "highlights": page.get("highlights", [])})

    return {
        "crawl_highlights": highlights,
        # Store structured page refs in exa_raw_results for the synthesizer to use
        "exa_raw_results": page_refs,
    }
