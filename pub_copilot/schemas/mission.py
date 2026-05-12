from enum import Enum
from typing import Literal, Optional

from pydantic import BaseModel, Field, model_validator


class MissionPillar(str, Enum):
    LOCAL_CATCHMENT = "LOCAL_CATCHMENT"
    IMPORTED_WATER = "IMPORTED_WATER"
    NEWWATER = "NEWWATER"
    DESALINATION = "DESALINATION"
    FLOOD_MANAGEMENT = "FLOOD_MANAGEMENT"
    SEA_LEVEL_RESILIENCE = "SEA_LEVEL_RESILIENCE"
    NET_ZERO_EMISSIONS = "NET_ZERO_EMISSIONS"


class RiskLevel(str, Enum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


class TradeOff(BaseModel):
    model_config = {"frozen": True}

    sacrificed_pillar: MissionPillar
    description: str = Field(..., min_length=20)
    risk_profile: RiskLevel
    quantitative_estimate: Optional[str] = Field(
        default=None,
        description="Numeric magnitude if citable (e.g., '+15% energy per m³')",
    )
    source_url: Optional[str] = Field(
        default=None,
        description="URL of the source that most directly supports this specific trade-off.",
    )


_SOLUTION_PHRASES = frozenset([
    "we should",
    "the solution is",
    "you must",
    "best approach",
    "optimal strategy",
    "recommended action",
    "we recommend",
    "the answer is",
    "you should",
    "the fix is",
    "the way forward",
])


class ResearchOutput(BaseModel):
    """
    Canonical output for every research response.
    Invariants enforced by validators:
      1. trade_offs must be non-empty — the system never produces uncontested answers.
      2. cited_claim must not contain prescriptive/solution language.
      3. No trade-off can sacrifice the same pillar that is the primary pillar.
    """

    cited_claim: str = Field(..., min_length=10)
    source_url: str = Field(..., pattern=r"^https?://")
    primary_pillar: MissionPillar
    trade_offs: list[TradeOff] = Field(
        ...,
        min_length=1,
        description="Non-empty list of zero-sum conflicts. A ResearchOutput with no trade-offs is invalid.",
    )
    risk_summary: str = Field(..., min_length=30)
    research_track: Literal["fast", "deep"]
    confidence_score: float = Field(..., ge=0.0, le=1.0)
    query_echo: str

    @model_validator(mode="after")
    def no_solution_language(self) -> "ResearchOutput":
        lowered = self.cited_claim.lower()
        for phrase in _SOLUTION_PHRASES:
            if phrase in lowered:
                raise ValueError(
                    f"cited_claim contains solution language ('{phrase}'). "
                    "The system surfaces trade-offs, not solutions."
                )
        return self

    @model_validator(mode="after")
    def primary_pillar_not_in_tradeoffs(self) -> "ResearchOutput":
        for t in self.trade_offs:
            if t.sacrificed_pillar == self.primary_pillar:
                raise ValueError(
                    f"sacrificed_pillar '{t.sacrificed_pillar}' matches primary_pillar "
                    "— a pillar cannot trade off against itself."
                )
        return self
