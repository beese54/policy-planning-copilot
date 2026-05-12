"""
Schema correctness tests for policy_planning_copilot.schemas.mission.

Tests verify the three invariants that are the system's correctness contract:
  1. ResearchOutput with trade_offs=[] is rejected (system always surfaces trade-offs).
  2. ResearchOutput with solution language in cited_claim is rejected.
  3. ResearchOutput with sacrificed_pillar == primary_pillar is rejected.
"""

import pytest
from pydantic import ValidationError

from policy_planning_copilot.schemas.mission import MissionPillar, RiskLevel, TradeOff, ResearchOutput
from policy_planning_copilot.schemas.evaluation import EvaluationPayload


# ── Fixtures ──────────────────────────────────────────────────────────────────

def valid_tradeoff(
    sacrificed: MissionPillar = MissionPillar.NET_ZERO_EMISSIONS,
) -> dict:
    return {
        "sacrificed_pillar": sacrificed,
        "description": "Expanding desalination capacity increases energy consumption significantly.",
        "risk_profile": RiskLevel.HIGH,
        "quantitative_estimate": "+3.5 kWh per m³ vs conventional treatment",
    }


def valid_output(**overrides) -> dict:
    base = {
        "cited_claim": (
            "Singapore's desalination plants consume approximately 3.5 kWh per cubic metre, "
            "compared to 0.3 kWh for conventional surface water treatment."
        ),
        "source_url": "https://pub.gov.sg/watersupply/fournationaltaps/desalination",
        "primary_pillar": MissionPillar.DESALINATION,
        "trade_offs": [valid_tradeoff()],
        "risk_summary": (
            "Scaling desalination to cover demand gaps directly conflicts with the "
            "2045 net-zero emissions target due to its high energy intensity."
        ),
        "research_track": "fast",
        "confidence_score": 0.85,
        "query_echo": "What is the energy cost of desalination in Singapore?",
    }
    base.update(overrides)
    return base


# ── Happy-path tests ──────────────────────────────────────────────────────────

class TestResearchOutputValid:
    def test_fast_track_valid(self):
        out = ResearchOutput.model_validate(valid_output(research_track="fast"))
        assert out.research_track == "fast"
        assert len(out.trade_offs) == 1

    def test_deep_track_valid(self):
        out = ResearchOutput.model_validate(valid_output(research_track="deep"))
        assert out.research_track == "deep"

    def test_multiple_tradeoffs(self):
        trade_offs = [
            valid_tradeoff(MissionPillar.NET_ZERO_EMISSIONS),
            valid_tradeoff(MissionPillar.SEA_LEVEL_RESILIENCE),
        ]
        out = ResearchOutput.model_validate(valid_output(trade_offs=trade_offs))
        assert len(out.trade_offs) == 2

    def test_confidence_score_bounds(self):
        out = ResearchOutput.model_validate(valid_output(confidence_score=0.0))
        assert out.confidence_score == 0.0
        out = ResearchOutput.model_validate(valid_output(confidence_score=1.0))
        assert out.confidence_score == 1.0

    def test_quantitative_estimate_optional(self):
        t = valid_tradeoff()
        t["quantitative_estimate"] = None
        out = ResearchOutput.model_validate(valid_output(trade_offs=[t]))
        assert out.trade_offs[0].quantitative_estimate is None


# ── Invariant 1: zero trade-offs is always invalid ────────────────────────────

class TestTradeOffMinLength:
    def test_empty_trade_offs_rejected(self):
        with pytest.raises(ValidationError) as exc_info:
            ResearchOutput.model_validate(valid_output(trade_offs=[]))
        errors = exc_info.value.errors()
        assert any("trade_offs" in str(e["loc"]) for e in errors)

    def test_none_trade_offs_rejected(self):
        data = valid_output()
        data["trade_offs"] = None
        with pytest.raises(ValidationError):
            ResearchOutput.model_validate(data)


# ── Invariant 2: no solution language in cited_claim ─────────────────────────

class TestNoSolutionLanguage:
    @pytest.mark.parametrize("phrase", [
        "we should expand desalination",
        "The solution is to build more reservoirs",
        "you must increase NEWater capacity",
        "The best approach is desalination",
        "Optimal strategy involves reverse osmosis",
        "Recommended action is flood barrier construction",
        "we recommend increasing imports",
        "The answer is to prioritise NEWater",
        "you should consider solar panels",
    ])
    def test_solution_phrase_rejected(self, phrase):
        data = valid_output(cited_claim=phrase + " according to recent studies.")
        with pytest.raises(ValidationError) as exc_info:
            ResearchOutput.model_validate(data)
        assert "solution language" in str(exc_info.value).lower()

    def test_neutral_claim_accepted(self):
        claim = (
            "Desalination capacity in Singapore is projected to double by 2060, "
            "requiring significant increases in energy infrastructure."
        )
        out = ResearchOutput.model_validate(valid_output(cited_claim=claim))
        assert out.cited_claim == claim


# ── Invariant 3: sacrificed_pillar cannot equal primary_pillar ───────────────

class TestNoPillarSelfReference:
    def test_self_referencing_pillar_rejected(self):
        t = valid_tradeoff(sacrificed=MissionPillar.DESALINATION)  # same as primary_pillar
        data = valid_output(primary_pillar=MissionPillar.DESALINATION, trade_offs=[t])
        with pytest.raises(ValidationError) as exc_info:
            ResearchOutput.model_validate(data)
        assert "cannot trade off against itself" in str(exc_info.value)

    def test_different_pillar_accepted(self):
        t = valid_tradeoff(sacrificed=MissionPillar.NET_ZERO_EMISSIONS)
        out = ResearchOutput.model_validate(
            valid_output(primary_pillar=MissionPillar.DESALINATION, trade_offs=[t])
        )
        assert out.trade_offs[0].sacrificed_pillar == MissionPillar.NET_ZERO_EMISSIONS


# ── Field-level validation tests ──────────────────────────────────────────────

class TestFieldValidation:
    def test_source_url_must_be_http(self):
        with pytest.raises(ValidationError):
            ResearchOutput.model_validate(valid_output(source_url="ftp://invalid.com/path"))

    def test_source_url_bare_domain_rejected(self):
        with pytest.raises(ValidationError):
            ResearchOutput.model_validate(valid_output(source_url="pub.gov.sg/page"))

    def test_confidence_above_one_rejected(self):
        with pytest.raises(ValidationError):
            ResearchOutput.model_validate(valid_output(confidence_score=1.1))

    def test_confidence_below_zero_rejected(self):
        with pytest.raises(ValidationError):
            ResearchOutput.model_validate(valid_output(confidence_score=-0.01))

    def test_risk_summary_too_short_rejected(self):
        with pytest.raises(ValidationError):
            ResearchOutput.model_validate(valid_output(risk_summary="Too short."))

    def test_invalid_research_track_rejected(self):
        with pytest.raises(ValidationError):
            ResearchOutput.model_validate(valid_output(research_track="medium"))

    def test_invalid_pillar_rejected(self):
        with pytest.raises(ValidationError):
            ResearchOutput.model_validate(valid_output(primary_pillar="UNKNOWN_PILLAR"))


# ── TradeOff schema tests ─────────────────────────────────────────────────────

class TestTradeOffSchema:
    def test_valid_tradeoff(self):
        t = TradeOff.model_validate(valid_tradeoff())
        assert t.risk_profile == RiskLevel.HIGH

    def test_description_too_short_rejected(self):
        data = valid_tradeoff()
        data["description"] = "Too brief."
        with pytest.raises(ValidationError):
            TradeOff.model_validate(data)

    def test_invalid_risk_level_rejected(self):
        data = valid_tradeoff()
        data["risk_profile"] = "EXTREME"
        with pytest.raises(ValidationError):
            TradeOff.model_validate(data)

    def test_frozen_immutability(self):
        t = TradeOff.model_validate(valid_tradeoff())
        with pytest.raises(Exception):
            t.risk_profile = RiskLevel.LOW  # type: ignore


# ── EvaluationPayload tests ───────────────────────────────────────────────────

class TestEvaluationPayload:
    def _valid(self, **overrides):
        base = {
            "run_id": "abc-123",
            "question_id": "Q-001",
            "question_text": "What are the energy trade-offs of desalination?",
            "research_track": "fast",
            "primary_pillar": "DESALINATION",
            "trade_off_count": 2,
            "cited_claim": "Desalination consumes ~3.5 kWh/m³.",
            "source_url": "https://pub.gov.sg",
            "risk_summary": "High energy intensity conflicts with net-zero target.",
        }
        base.update(overrides)
        return base

    def test_valid_with_scores(self):
        p = EvaluationPayload.model_validate(
            self._valid(tradeoff_accuracy_score=4, context_relevance_score=5)
        )
        assert p.tradeoff_accuracy_score == 4

    def test_score_below_range_rejected(self):
        with pytest.raises(ValidationError):
            EvaluationPayload.model_validate(self._valid(tradeoff_accuracy_score=0))

    def test_score_above_range_rejected(self):
        with pytest.raises(ValidationError):
            EvaluationPayload.model_validate(self._valid(context_relevance_score=6))

    def test_no_scores_valid(self):
        p = EvaluationPayload.model_validate(self._valid())
        assert p.tradeoff_accuracy_score is None
        assert p.context_relevance_score is None

    def test_model_score_out_of_range_rejected(self):
        with pytest.raises(ValidationError):
            EvaluationPayload.model_validate(self._valid(model_tradeoff_score=1.5))
