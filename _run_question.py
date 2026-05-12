import sys, json, asyncio
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from policy_planning_copilot.graph.build import compiled_graph

idx = int(sys.argv[1]) - 1  # 1-indexed
questions = json.loads(
    (Path(__file__).parent / "policy_planning_copilot/question_gen/questions.json").read_text(encoding="utf-8")
)["questions"]
q = questions[idx]

state = asyncio.run(compiled_graph.ainvoke({
    "raw_query": q["question_text"],
    "selected_track": q.get("suggested_track"),
    "exa_raw_results": [], "crawl_urls": [], "crawl_highlights": [],
    "validation_errors": [], "retry_count": 0, "max_retries": 3,
}))

out = state.get("validated_output")
result = {
    "question": q,
    "track": state.get("track_decision"),
    "confidence": out.confidence_score if out else None,
    "cited_claim": out.cited_claim if out else None,
    "source_url": out.source_url if out else None,
    "primary_pillar": out.primary_pillar.value if out else None,
    "trade_offs": [
        {
            "risk": t.risk_profile.value,
            "pillar": t.sacrificed_pillar.value,
            "description": t.description,
            "estimate": t.quantitative_estimate,
            "source": t.source_url,
        }
        for t in (out.trade_offs if out else [])
    ],
    "risk_summary": out.risk_summary if out else None,
    "validation_errors": state.get("validation_errors", []),
}
print(json.dumps(result, ensure_ascii=False, indent=2))
