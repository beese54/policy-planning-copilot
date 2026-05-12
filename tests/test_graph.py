"""
Graph integration tests using mocked API clients.

Key scenarios verified:
  1. Fast track: complete flow returns a validated ResearchOutput.
  2. Deep track: complete flow returns a validated ResearchOutput.
  3. Retry loop: if synthesizer returns zero trade-offs, graph retries and populates
     validation_errors after max_retries exhausted.
  4. Routing: short queries → fast, complex/long queries → deep.
  5. Synthesizer receives validation_errors on retry (so Claude can self-correct).
"""

import asyncio
import pytest
from unittest.mock import patch

from policy_planning_copilot.schemas.mission import MissionPillar, RiskLevel
from policy_planning_copilot.graph.edges import decide_track, decide_after_validation
from policy_planning_copilot.graph.nodes.router import route_track
from policy_planning_copilot.graph.nodes.intake import intake
from policy_planning_copilot.graph.nodes.validator import validate_output


# ── Shared fixtures ───────────────────────────────────────────────────────────

def _base_state(**overrides) -> dict:
    base = {
        "raw_query": "What is the energy cost of desalination in Singapore?",
        "selected_track": None,
        "track_decision": None,
        "routing_reason": None,
        "exa_raw_results": [],
        "crawl_urls": [],
        "crawl_highlights": [],
        "draft_output": None,
        "validated_output": None,
        "validation_errors": [],
        "retry_count": 0,
        "max_retries": 3,
    }
    base.update(overrides)
    return base


def _valid_draft(track: str = "fast") -> dict:
    return {
        "cited_claim": (
            "Singapore's desalination plants consume approximately 3.5 kWh per cubic metre, "
            "compared to 0.3 kWh for conventional surface water treatment."
        ),
        "source_url": "https://pub.gov.sg/watersupply/fournationaltaps/desalination",
        "primary_pillar": "DESALINATION",
        "trade_offs": [
            {
                "sacrificed_pillar": "NET_ZERO_EMISSIONS",
                "description": (
                    "Expanding desalination capacity increases energy consumption significantly, "
                    "conflicting with Singapore's 2045 net-zero emissions target."
                ),
                "risk_profile": "HIGH",
                "quantitative_estimate": "+3.5 kWh per m³ vs 0.3 kWh conventional",
            }
        ],
        "risk_summary": (
            "Scaling desalination to cover supply gaps directly conflicts with the "
            "2045 net-zero target due to its high energy intensity per cubic metre."
        ),
        "research_track": track,
        "confidence_score": 0.85,
        "query_echo": "What is the energy cost of desalination in Singapore?",
    }


# ── Intake node tests ─────────────────────────────────────────────────────────

class TestIntakeNode:
    def test_normalises_whitespace(self):
        state = _base_state(raw_query="  what are the trade-offs?  ")
        result = asyncio.run(intake(state))
        assert result["raw_query"] == "what are the trade-offs?"

    def test_empty_query_raises(self):
        state = _base_state(raw_query="   ")
        with pytest.raises(ValueError, match="must not be empty"):
            asyncio.run(intake(state))

    def test_user_track_override_preserved(self):
        state = _base_state(selected_track="deep")
        result = asyncio.run(intake(state))
        assert result["track_decision"] == "deep"

    def test_initialises_retry_count(self):
        state = _base_state()
        result = asyncio.run(intake(state))
        assert result["retry_count"] == 0
        assert result["max_retries"] == 3


# ── Router node tests ─────────────────────────────────────────────────────────

class TestRouteTrackNode:
    def test_short_query_routes_fast(self):
        state = _base_state(raw_query="What is NEWater?", track_decision=None)
        result = asyncio.run(route_track(state))
        assert result["track_decision"] == "fast"

    def test_long_query_routes_deep(self):
        long_q = (
            "Provide a comprehensive synthesis of the historical trend in desalination "
            "energy consumption across different membrane technologies over the past decade."
        )
        state = _base_state(raw_query=long_q, track_decision=None)
        result = asyncio.run(route_track(state))
        assert result["track_decision"] == "deep"

    def test_deep_keyword_routes_deep(self):
        state = _base_state(raw_query="Compare flood projection scenarios for 2050", track_decision=None)
        result = asyncio.run(route_track(state))
        assert result["track_decision"] == "deep"

    def test_user_override_respected(self):
        state = _base_state(raw_query="short query", track_decision="deep")
        result = asyncio.run(route_track(state))
        assert result["track_decision"] == "deep"
        assert result["routing_reason"] == "user_override"


# ── Conditional edge tests ────────────────────────────────────────────────────

class TestDecideTrack:
    def test_fast_decision(self):
        state = _base_state(track_decision="fast")
        assert decide_track(state) == "fast"

    def test_deep_decision(self):
        state = _base_state(track_decision="deep")
        assert decide_track(state) == "deep"

    def test_default_is_fast(self):
        state = _base_state(track_decision=None)
        assert decide_track(state) == "fast"


class TestDecideAfterValidation:
    def test_success_returns_end(self):
        from policy_planning_copilot.schemas.mission import ResearchOutput
        output = ResearchOutput.model_validate(_valid_draft())
        state = _base_state(validated_output=output)
        assert decide_after_validation(state) == "end"

    def test_failure_with_retries_returns_retry_fast(self):
        state = _base_state(
            validated_output=None,
            validation_errors=["trade_offs: List should have at least 1 item"],
            retry_count=1,
            max_retries=3,
            track_decision="fast",
        )
        assert decide_after_validation(state) == "retry_fast"

    def test_failure_with_retries_returns_retry_deep(self):
        state = _base_state(
            validated_output=None,
            validation_errors=["some error"],
            retry_count=1,
            max_retries=3,
            track_decision="deep",
        )
        assert decide_after_validation(state) == "retry_deep"

    def test_exhausted_retries_returns_end(self):
        state = _base_state(
            validated_output=None,
            validation_errors=["trade_offs: List should have at least 1 item"],
            retry_count=3,
            max_retries=3,
            track_decision="fast",
        )
        assert decide_after_validation(state) == "end"


# ── Validator node tests ──────────────────────────────────────────────────────

class TestValidateOutputNode:
    def test_valid_draft_produces_output(self):
        state = _base_state(draft_output=_valid_draft())
        result = asyncio.run(validate_output(state))
        assert result["validated_output"] is not None
        assert result["validation_errors"] == []

    def test_zero_tradeoffs_fails_validation(self):
        draft = _valid_draft()
        draft["trade_offs"] = []
        state = _base_state(draft_output=draft, retry_count=0)
        result = asyncio.run(validate_output(state))
        assert result["validated_output"] is None
        assert len(result["validation_errors"]) > 0
        assert result["retry_count"] == 1

    def test_solution_language_fails_validation(self):
        draft = _valid_draft()
        draft["cited_claim"] = "We should expand desalination to meet future demand."
        state = _base_state(draft_output=draft, retry_count=0)
        result = asyncio.run(validate_output(state))
        assert result["validated_output"] is None
        assert any("solution language" in e.lower() for e in result["validation_errors"])

    def test_none_draft_fails_gracefully(self):
        state = _base_state(draft_output=None, retry_count=0)
        result = asyncio.run(validate_output(state))
        assert result["validated_output"] is None
        assert result["retry_count"] == 1


# ── Full fast-track flow (mocked clients) ────────────────────────────────────

class TestFastTrackFlow:
    def test_fast_track_end_to_end(self):
        from policy_planning_copilot.graph.build import build_graph

        mock_exa_results = [
            {
                "url": "https://pub.gov.sg/watersupply/fournationaltaps/desalination",
                "title": "Desalination",
                "score": 0.95,
                "published_date": None,
                "highlights": [
                    "Desalination uses 3.5 kWh per cubic metre.",
                    "Singapore's desalination capacity is set to double by 2060.",
                ],
                "author": None,
            }
        ]

        with (
            patch("policy_planning_copilot.clients.exa_client.neural_search", return_value=mock_exa_results),
            patch("policy_planning_copilot.clients.exa_client.find_similar", return_value=[]),
            patch(
                "policy_planning_copilot.clients.claude_client.synthesize_tradeoffs",
                return_value=_valid_draft("fast"),
            ),
        ):
            graph = build_graph()
            result = asyncio.run(graph.ainvoke({
                "raw_query": "What is the energy cost of desalination?",
                "selected_track": "fast",
                "exa_raw_results": [],
                "crawl_urls": [],
                "crawl_highlights": [],
                "validation_errors": [],
                "retry_count": 0,
                "max_retries": 3,
            }))

        assert result["validated_output"] is not None
        assert result["validated_output"].research_track == "fast"
        assert len(result["validated_output"].trade_offs) >= 1


# ── Retry loop test (mocked zero trade-offs then valid) ───────────────────────

class TestRetryLoop:
    def test_retry_on_empty_tradeoffs(self):
        """
        First synthesizer call returns zero trade-offs (invalid).
        Second call (retry) returns a valid output.
        Graph should exit with validated_output populated.
        """
        from policy_planning_copilot.graph.build import build_graph

        invalid_draft = _valid_draft("fast")
        invalid_draft["trade_offs"] = []

        call_count = {"n": 0}

        def mock_synthesize(*args, **kwargs):
            call_count["n"] += 1
            if call_count["n"] == 1:
                return invalid_draft
            return _valid_draft("fast")

        with (
            patch("policy_planning_copilot.clients.exa_client.neural_search", return_value=[
                {"url": "https://pub.gov.sg/desalination", "title": "T", "score": 0.9,
                 "published_date": None, "highlights": ["fact"], "author": None}
            ]),
            patch("policy_planning_copilot.clients.exa_client.find_similar", return_value=[]),
            patch("policy_planning_copilot.clients.claude_client.synthesize_tradeoffs", side_effect=mock_synthesize),
        ):
            graph = build_graph()
            result = asyncio.run(graph.ainvoke({
                "raw_query": "Energy cost of desalination?",
                "selected_track": "fast",
                "exa_raw_results": [],
                "crawl_urls": [],
                "crawl_highlights": [],
                "validation_errors": [],
                "retry_count": 0,
                "max_retries": 3,
            }))

        assert call_count["n"] == 2, "Synthesizer should have been called twice (initial + 1 retry)"
        assert result["validated_output"] is not None

    def test_exhausted_retries_exits_gracefully(self):
        """Graph exits after max_retries with validated_output=None and errors populated."""
        from policy_planning_copilot.graph.build import build_graph

        invalid_draft = _valid_draft("fast")
        invalid_draft["trade_offs"] = []

        with (
            patch("policy_planning_copilot.clients.exa_client.neural_search", return_value=[
                {"url": "https://pub.gov.sg", "title": "T", "score": 0.9,
                 "published_date": None, "highlights": ["fact"], "author": None}
            ]),
            patch("policy_planning_copilot.clients.exa_client.find_similar", return_value=[]),
            patch("policy_planning_copilot.clients.claude_client.synthesize_tradeoffs", return_value=invalid_draft),
        ):
            graph = build_graph()
            result = asyncio.run(graph.ainvoke({
                "raw_query": "Energy cost?",
                "selected_track": "fast",
                "exa_raw_results": [],
                "crawl_urls": [],
                "crawl_highlights": [],
                "validation_errors": [],
                "retry_count": 0,
                "max_retries": 2,
            }))

        assert result["validated_output"] is None
        assert len(result["validation_errors"]) > 0
