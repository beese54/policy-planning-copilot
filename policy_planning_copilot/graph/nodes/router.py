import re

from policy_planning_copilot.schemas.graph_state import ResearchState

# Patterns that suggest multi-source synthesis is needed → deep track
_DEEP_PATTERNS = re.compile(
    r"\b(compare|synthesise|synthesize|across|multiple|historical|trend|"
    r"decade|projection|forecast|scenario|comprehensive|in-depth|detailed)\b",
    re.IGNORECASE,
)

_DEEP_WORD_COUNT_THRESHOLD = 12


async def route_track(state: ResearchState) -> dict:
    """
    Decide whether to use the fast or deep research track.
    A user-provided track_decision (from intake) is respected as-is.
    Otherwise, a heuristic on query length and keywords decides.
    """
    if state.get("track_decision") in ("fast", "deep"):
        # User override — honour it
        return {
            "track_decision": state["track_decision"],
            "routing_reason": "user_override",
        }

    query = state["raw_query"]
    word_count = len(query.split())

    if word_count >= _DEEP_WORD_COUNT_THRESHOLD or _DEEP_PATTERNS.search(query):
        decision = "deep"
        reason = "query complexity" if not _DEEP_PATTERNS.search(query) else "deep-research keyword detected"
    else:
        decision = "fast"
        reason = "short factual query"

    return {
        "track_decision": decision,
        "routing_reason": reason,
    }
