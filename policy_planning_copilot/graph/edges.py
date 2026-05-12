from policy_planning_copilot.schemas.graph_state import ResearchState


def decide_track(state: ResearchState) -> str:
    """Route to 'fast' or 'deep' node group after route_track."""
    return state.get("track_decision") or "fast"


def decide_after_validation(state: ResearchState) -> str:
    """
    After validate_output:
      - 'end'            if validated_output is present (success)
      - 'retry_fast'     if retries remain and track is fast
      - 'retry_deep'     if retries remain and track is deep
      - 'end'            if max_retries exhausted (graph exits with validation_errors populated)
    """
    if state.get("validated_output") is not None:
        return "end"

    retry_count = state.get("retry_count", 0)
    max_retries = state.get("max_retries", 3)

    if retry_count < max_retries:
        track = state.get("track_decision", "fast")
        return f"retry_{track}"

    return "end"
