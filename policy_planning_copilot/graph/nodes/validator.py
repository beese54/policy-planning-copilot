from pydantic import ValidationError

from policy_planning_copilot.schemas.graph_state import ResearchState
from policy_planning_copilot.schemas.mission import ResearchOutput


async def validate_output(state: ResearchState) -> dict:
    """
    Attempt to parse draft_output into a ResearchOutput.
    On success: sets validated_output and clears validation_errors.
    On failure: appends errors and increments retry_count.
    The graph's conditional edge reads these fields to decide whether to retry.
    """
    draft = state.get("draft_output")
    if draft is None:
        return {
            "validated_output": None,
            "validation_errors": ["draft_output is None — synthesizer produced no output."],
            "retry_count": state.get("retry_count", 0) + 1,
        }

    try:
        output = ResearchOutput.model_validate(draft)
        return {
            "validated_output": output,
            "validation_errors": [],
        }
    except ValidationError as exc:
        errors = [f"{'.'.join(str(loc) for loc in e['loc'])}: {e['msg']}" for e in exc.errors()]
        return {
            "validated_output": None,
            "validation_errors": errors,
            "retry_count": state.get("retry_count", 0) + 1,
        }
