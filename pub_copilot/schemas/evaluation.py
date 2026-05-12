from datetime import datetime
from typing import Optional

from pydantic import BaseModel, Field


class EvaluationPayload(BaseModel):
    """
    Contract between the Streamlit dashboard and MLflow.
    Human scores (1-5) are logged as metrics; model scores are added in Phase 3.
    """

    run_id: str = Field(..., description="UUID for this evaluation session")
    question_id: str
    question_text: str
    research_track: str                        # "fast" | "deep"
    primary_pillar: str
    trade_off_count: int
    cited_claim: str
    source_url: str
    risk_summary: str

    # Human scores — required before MLflow submission
    tradeoff_accuracy_score: Optional[int] = Field(
        default=None, ge=1, le=5,
        description="How accurately are trade-offs surfaced? (1=poor, 5=excellent)",
    )
    context_relevance_score: Optional[int] = Field(
        default=None, ge=1, le=5,
        description="Is the output relevant to PUB's mission context? (1=poor, 5=excellent)",
    )
    evaluator_notes: Optional[str] = None
    evaluated_at: Optional[datetime] = None

    # Phase 3: frontier model automated scores (0.0 – 1.0)
    model_tradeoff_score: Optional[float] = Field(
        default=None, ge=0.0, le=1.0,
        description="Frontier model's predicted trade-off accuracy",
    )
    model_relevance_score: Optional[float] = Field(
        default=None, ge=0.0, le=1.0,
        description="Frontier model's predicted context relevance",
    )
