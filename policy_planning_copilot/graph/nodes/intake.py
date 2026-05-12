from policy_planning_copilot.schemas.graph_state import ResearchState


async def intake(state: ResearchState) -> dict:
    """
    Normalise the raw query and propagate any user-specified track override.
    Returns only the keys it modifies.
    """
    query = state["raw_query"].strip()
    if not query:
        raise ValueError("raw_query must not be empty.")

    return {
        "raw_query": query,
        "track_decision": state.get("selected_track"),  # may be None
        "retry_count": state.get("retry_count", 0),
        "max_retries": state.get("max_retries", 3),
        "exa_raw_results": [],
        "crawl_urls": [],
        "crawl_highlights": [],
        "validation_errors": [],
    }
