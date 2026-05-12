from typing import Literal

from policy_planning_copilot.schemas.graph_state import ResearchState
from policy_planning_copilot.clients import claude_client


async def fast_synthesize(state: ResearchState) -> dict:
    """Synthesize a ResearchOutput dict from Exa search results."""
    return await _synthesize(state, track="fast")


async def deep_synthesize(state: ResearchState) -> dict:
    """Synthesize a ResearchOutput dict from Firecrawl page highlights."""
    return await _synthesize(state, track="deep")


async def _synthesize(
    state: ResearchState, track: Literal["fast", "deep"]
) -> dict:
    context_blocks = state.get("exa_raw_results", [])
    validation_errors = state.get("validation_errors", []) or None

    draft = claude_client.synthesize_tradeoffs(
        query=state["raw_query"],
        context_blocks=context_blocks,
        track=track,
        validation_errors=validation_errors if validation_errors else None,
    )

    # Ensure the track field matches what the graph routed
    if isinstance(draft, dict):
        draft["research_track"] = track
        draft["query_echo"] = state["raw_query"]

    return {"draft_output": draft}
