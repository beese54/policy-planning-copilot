"""
LangGraph StateGraph assembly for the PUB Research Copilot.

Graph topology:
  START → intake → route_track
    ├── "fast" → exa_search → exa_similar → fast_synthesize → validate_output
    └── "deep" → firecrawl_seed → extract_highlights → deep_synthesize → validate_output
                                                              ↓
                                          decide_after_validation()
                                 ┌──────────────┴──────────────────────┐
                               "end"                           "retry_fast" / "retry_deep"
                                 ↓                             (re-enters synthesizer)
                                END
"""

from langgraph.graph import StateGraph, END

from policy_planning_copilot.schemas.graph_state import ResearchState
from policy_planning_copilot.graph.edges import decide_track, decide_after_validation
from policy_planning_copilot.graph.nodes.intake import intake
from policy_planning_copilot.graph.nodes.router import route_track
from policy_planning_copilot.graph.nodes.fast_track import exa_search, exa_similar
from policy_planning_copilot.graph.nodes.deep_track import firecrawl_seed, extract_highlights
from policy_planning_copilot.graph.nodes.synthesizer import fast_synthesize, deep_synthesize
from policy_planning_copilot.graph.nodes.validator import validate_output


def build_graph():
    graph = StateGraph(ResearchState)

    # ── Register nodes ──────────────────────────────────────────────────────
    graph.add_node("intake", intake)
    graph.add_node("route_track", route_track)

    # Fast track
    graph.add_node("exa_search", exa_search)
    graph.add_node("exa_similar", exa_similar)
    graph.add_node("fast_synthesize", fast_synthesize)

    # Deep track
    graph.add_node("firecrawl_seed", firecrawl_seed)
    graph.add_node("extract_highlights", extract_highlights)
    graph.add_node("deep_synthesize", deep_synthesize)

    # Shared validation
    graph.add_node("validate_output", validate_output)

    # ── Static edges ────────────────────────────────────────────────────────
    graph.set_entry_point("intake")
    graph.add_edge("intake", "route_track")

    # Fast track chain
    graph.add_edge("exa_search", "exa_similar")
    graph.add_edge("exa_similar", "fast_synthesize")
    graph.add_edge("fast_synthesize", "validate_output")

    # Deep track chain
    graph.add_edge("firecrawl_seed", "extract_highlights")
    graph.add_edge("extract_highlights", "deep_synthesize")
    graph.add_edge("deep_synthesize", "validate_output")

    # ── Conditional edges ───────────────────────────────────────────────────
    graph.add_conditional_edges(
        "route_track",
        decide_track,
        {
            "fast": "exa_search",
            "deep": "firecrawl_seed",
        },
    )

    graph.add_conditional_edges(
        "validate_output",
        decide_after_validation,
        {
            "end": END,
            "retry_fast": "fast_synthesize",   # retry: skip search, re-synthesize with errors
            "retry_deep": "deep_synthesize",   # retry: skip crawl, re-synthesize with errors
        },
    )

    return graph.compile()


# Module-level singleton — both Streamlit and tests import the same compiled graph
compiled_graph = build_graph()
