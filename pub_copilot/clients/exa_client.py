"""
Exa.ai client wrapper for the fast research track.
Exposes async-compatible neural_search() and find_similar().
"""

import os
from typing import Optional

from dotenv import load_dotenv
from exa_py import Exa
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

load_dotenv()

_NUM_RESULTS_DEFAULT = int(os.getenv("FAST_TRACK_NUM_RESULTS", "5"))


def _make_client() -> Exa:
    api_key = os.getenv("EXA_API_KEY")
    if not api_key:
        raise EnvironmentError("EXA_API_KEY is not set. Check your .env file.")
    return Exa(api_key=api_key)


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=10),
    retry=retry_if_exception_type(Exception),
    reraise=True,
)
def neural_search(query: str, num_results: int = _NUM_RESULTS_DEFAULT) -> list[dict]:
    """
    Exa neural search. Returns a list of result dicts with keys:
      id, url, title, score, published_date, author, highlights, text (if requested)
    """
    client = _make_client()
    results = client.search(
        query,
        num_results=num_results,
        contents={"highlights": {"max_characters": 600}},
    )
    return [_result_to_dict(r) for r in results.results]


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=10),
    retry=retry_if_exception_type(Exception),
    reraise=True,
)
def find_similar(url: str, num_results: int = 3) -> list[dict]:
    """
    Exa findSimilar — returns pages semantically related to the given URL.
    Used after neural_search to expand the evidence base from the top result.
    """
    client = _make_client()
    results = client.find_similar(
        url,
        num_results=num_results,
        contents={"highlights": {"max_characters": 600}},
    )
    return [_result_to_dict(r) for r in results.results]


def _result_to_dict(result) -> dict:
    highlights: list[str] = []
    if hasattr(result, "highlights") and result.highlights:
        highlights = result.highlights

    return {
        "url": getattr(result, "url", ""),
        "title": getattr(result, "title", ""),
        "score": getattr(result, "score", 0.0),
        "published_date": getattr(result, "published_date", None),
        "highlights": highlights,
        "author": getattr(result, "author", None),
    }
