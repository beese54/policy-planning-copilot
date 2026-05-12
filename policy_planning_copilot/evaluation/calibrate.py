"""
Mines human_model_delta patterns from scored MLflow runs.

Outputs:
  - Delta statistics grouped by pillar and research_track (stdout)
  - few_shot_examples.json: lowest-delta runs formatted as judge calibration examples

Usage:
    python -m policy_planning_copilot.evaluation.calibrate
"""

import json
import os
import tempfile
from collections import defaultdict
from pathlib import Path

import mlflow
from mlflow.tracking import MlflowClient
from dotenv import load_dotenv

_ENV_PATH = Path(__file__).resolve().parents[2] / ".env"
load_dotenv(dotenv_path=_ENV_PATH, override=True)

_EXPERIMENT_NAME = "pub_research_alignment"
_FALLBACK_TRACKING_URI = "sqlite:///C:/Users/allti/AppData/Local/pub_copilot/mlruns.db"
_FEW_SHOT_PATH = Path(__file__).parent / "few_shot_examples.json"
_FEW_SHOT_COUNT = 5


def _setup_mlflow() -> MlflowClient:
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", _FALLBACK_TRACKING_URI)
    mlflow.set_tracking_uri(tracking_uri)
    return MlflowClient()


def _extract_excerpt(artifact_json: str) -> str:
    """Compact excerpt from full_research_output.json: cited_claim + first trade-off."""
    try:
        data = json.loads(artifact_json)
        claim = data.get("cited_claim", "")[:300]
        trades = data.get("trade_offs", [])
        first_trade = ""
        if trades:
            t = trades[0]
            first_trade = (
                f" | Trade-off: {t.get('sacrificed_pillar', '')} - "
                f"{t.get('description', '')[:150]} ({t.get('risk_profile', '')})"
            )
        return (claim + first_trade).strip()
    except Exception:
        return artifact_json[:400]


def run_calibration() -> None:
    client = _setup_mlflow()
    exp = client.get_experiment_by_name(_EXPERIMENT_NAME)
    if exp is None:
        raise ValueError(f"Experiment '{_EXPERIMENT_NAME}' not found.")

    runs = client.search_runs(
        [exp.experiment_id],
        filter_string="metrics.human_model_delta > 0",
        max_results=1000,
    )

    if not runs:
        print("No scored runs found (need both human and model scores).")
        return

    print(f"Found {len(runs)} runs with human_model_delta.\n")

    by_pillar: dict[str, list[float]] = defaultdict(list)
    by_track: dict[str, list[float]] = defaultdict(list)
    all_entries = []

    for r in runs:
        delta = r.data.metrics.get("human_model_delta")
        if delta is None:
            continue
        pillar = r.data.params.get("primary_pillar", "unknown")
        track = r.data.params.get("research_track", "unknown")
        q_text = r.data.params.get("question_text", "")
        h_ta = r.data.metrics.get("tradeoff_accuracy_score")
        m_ta = r.data.metrics.get("model_tradeoff_score")
        h_cr = r.data.metrics.get("context_relevance_score")
        m_cr = r.data.metrics.get("model_relevance_score")

        by_pillar[pillar].append(delta)
        by_track[track].append(delta)
        all_entries.append({
            "run_id": r.info.run_id,
            "pillar": pillar,
            "track": track,
            "question": q_text,
            "delta": delta,
            "human_ta": h_ta,
            "model_ta": m_ta,
            "human_cr": h_cr,
            "model_cr": m_cr,
        })

    print("-- Average delta by pillar ---------------------------------------------")
    pillar_avgs = {p: sum(v) / len(v) for p, v in by_pillar.items()}
    for p, avg in sorted(pillar_avgs.items(), key=lambda x: -x[1]):
        n = len(by_pillar[p])
        bar = "#" * int(avg * 20)
        print(f"  {p:<30} {avg:.3f}  {bar}  (n={n})")

    print("\n-- Average delta by research track ------------------------------------")
    for t, vals in sorted(by_track.items()):
        avg = sum(vals) / len(vals)
        print(f"  {t:<10} {avg:.3f}  (n={len(vals)})")

    print("\n-- Highest disagreement (top 5) ---------------------------------------")
    worst = sorted(all_entries, key=lambda x: -x["delta"])[:5]
    for e in worst:
        print(f"  delta={e['delta']:.3f}  {e['pillar']}/{e['track']}  {e['question'][:80]}")

    print("\n-- Best agreement -- few-shot candidates ------------------------------")
    best = sorted(all_entries, key=lambda x: x["delta"])[:_FEW_SHOT_COUNT]
    for e in best:
        print(f"  delta={e['delta']:.3f}  {e['pillar']}/{e['track']}  {e['question'][:80]}")

    print(f"\nBuilding {len(best)} few-shot examples (downloading artifacts)...")
    examples = []
    for e in best:
        with tempfile.TemporaryDirectory() as tmp_dir:
            try:
                artifact_path = client.download_artifacts(
                    e["run_id"], "full_research_output.json", tmp_dir
                )
                raw = Path(artifact_path).read_text(encoding="utf-8")
                excerpt = _extract_excerpt(raw)
            except Exception as exc:
                print(f"  Warning: could not download artifact for {e['run_id'][:8]}: {exc}")
                excerpt = "(artifact unavailable)"

        h_ta, m_ta, h_cr, m_cr = e["human_ta"], e["model_ta"], e["human_cr"], e["model_cr"]
        h_norm = round((h_ta - 1) / 4.0, 4) if h_ta is not None else None
        h_cr_norm = round((h_cr - 1) / 4.0, 4) if h_cr is not None else None

        reasoning = (
            f"Human scored TA {h_ta}/5 (→ {h_norm:.2f}), LLM scored {m_ta:.2f} — "
            f"delta={e['delta']:.3f}. "
            f"Human scored CR {h_cr}/5 (→ {h_cr_norm:.2f}), LLM scored {m_cr:.2f}."
        ) if h_ta and m_ta else "scores unavailable"

        examples.append({
            "question": e["question"],
            "pillar": e["pillar"],
            "research_track": e["track"],
            "key_output_excerpt": excerpt,
            "correct_tradeoff_accuracy": h_norm,
            "correct_context_relevance": h_cr_norm,
            "reasoning": reasoning,
        })
        print(f"  [ok] {e['run_id'][:8]}  delta={e['delta']:.3f}")

    _FEW_SHOT_PATH.write_text(
        json.dumps(examples, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\nWrote {len(examples)} few-shot examples -> {_FEW_SHOT_PATH}")

    worst_pillars = sorted(pillar_avgs.items(), key=lambda x: -x[1])[:3]
    print("\n-- Highest-delta pillars (add scoring anchors in judge prompt) --------")
    for p, avg in worst_pillars:
        print(f"  {p}: avg delta={avg:.3f}")


if __name__ == "__main__":
    run_calibration()
