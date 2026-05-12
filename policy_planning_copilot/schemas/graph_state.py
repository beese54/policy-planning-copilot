import operator
from typing import Annotated, Optional, TypedDict

from policy_planning_copilot.schemas.mission import ResearchOutput


class ResearchState(TypedDict):
    # ── Input ──────────────────────────────────────────────────────────────
    raw_query: str
    selected_track: Optional[str]          # user override: "fast" | "deep" | None

    # ── Routing ────────────────────────────────────────────────────────────
    track_decision: Optional[str]          # final decision after route_track node
    routing_reason: Optional[str]

    # ── Fast track working memory ──────────────────────────────────────────
    # operator.add reducer: exa_search and exa_similar both append results safely
    exa_raw_results: Annotated[list[dict], operator.add]

    # ── Deep track working memory ──────────────────────────────────────────
    crawl_urls: Annotated[list[str], operator.add]
    crawl_highlights: Annotated[list[str], operator.add]

    # ── Synthesis ──────────────────────────────────────────────────────────
    draft_output: Optional[dict]           # pre-validation dict from synthesizer
    validated_output: Optional[ResearchOutput]
    validation_errors: Annotated[list[str], operator.add]

    # ── Retry control ──────────────────────────────────────────────────────
    retry_count: int
    max_retries: int
