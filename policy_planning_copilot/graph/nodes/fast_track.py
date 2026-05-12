from policy_planning_copilot.schemas.graph_state import ResearchState
from policy_planning_copilot.clients import exa_client


async def exa_search(state: ResearchState) -> dict:
    """Neural search on the raw query. Returns raw Exa result dicts."""
    results = exa_client.neural_search(state["raw_query"])
    return {"exa_raw_results": results}


async def exa_similar(state: ResearchState) -> dict:
    """
    findSimilar on the top-scoring result URL to expand the evidence base.
    Skips gracefully if no results exist from the search step.
    """
    results = state.get("exa_raw_results", [])
    if not results:
        return {"exa_raw_results": []}

    top_url = results[0].get("url", "")
    if not top_url:
        return {"exa_raw_results": []}

    similar = exa_client.find_similar(top_url)
    return {"exa_raw_results": similar}
