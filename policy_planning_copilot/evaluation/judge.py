"""
LLM-as-judge scorer for the Policy Planning Copilot.

Reads completed MLflow evaluation runs, scores each research output with Claude
against the same criteria the human evaluator used, then patches model_tradeoff_score,
model_relevance_score, and human_model_delta back onto the existing MLflow run.

CLI usage:
    python -m policy_planning_copilot.evaluation.judge
    python -m policy_planning_copilot.evaluation.judge --rescore-top 10
"""

import argparse
import json
import os
import tempfile
from pathlib import Path

import anthropic
import mlflow
from mlflow.tracking import MlflowClient
from dotenv import load_dotenv
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

_ENV_PATH = Path(__file__).resolve().parents[2] / ".env"
load_dotenv(dotenv_path=_ENV_PATH, override=True)

_SYNTHESIS_MODEL = os.getenv("SYNTHESIS_MODEL", "claude-sonnet-4-6")
_EXPERIMENT_NAME = "pub_research_alignment"
_FALLBACK_TRACKING_URI = "sqlite:///C:/Users/allti/AppData/Local/pub_copilot/mlruns.db"
_FEW_SHOT_PATH = Path(__file__).parent / "few_shot_examples.json"

_JUDGE_SYSTEM_PROMPT_BASE = """\
You are an expert evaluator assessing AI-generated research outputs on policy and engineering trade-offs.
You are calibrated against a human domain expert who evaluated 100+ outputs from Singapore's PUB water authority.

Scoring criteria (return values between 0.0 and 1.0 inclusive):

tradeoff_accuracy: How accurately does the output identify the pillars in genuine conflict?
  1.0 — All core conflicts are correctly named with accurate descriptions and risk levels
  0.75 — Main conflicts identified; minor pillar mislabelling or risk miscalibration
  0.5  — Some conflicts present but incomplete; key tensions missed or mislabelled
  0.25 — Few relevant trade-offs; mostly generic or tangentially related
  0.0  — No meaningful trade-offs; wrong pillars; fabricated conflicts

context_relevance: How relevant is the output to the specific research question asked?
  1.0 — Cited claim and trade-offs directly and precisely address the question
  0.75 — Mostly on-target; minor drift from the specific question context
  0.5  — Partially relevant; generic water/policy trade-offs that could fit many questions
  0.25 — Weak match; output addresses a related but different question
  0.0  — Off-topic or completely non-responsive to the question

Return ONLY valid JSON, no preamble:
{"tradeoff_accuracy": <float 0.0-1.0>, "context_relevance": <float 0.0-1.0>, "reasoning": "<one sentence>"}
"""


def _format_example(e: dict) -> str:
    ta = e.get("correct_tradeoff_accuracy")
    cr = e.get("correct_context_relevance")
    return (
        f"Question: {e.get('question', '')}\n"
        f"Pillar: {e.get('pillar', '')} | Track: {e.get('research_track', '')}\n"
        f"Output excerpt: {e.get('key_output_excerpt', '')}\n"
        f"Expert scores → tradeoff_accuracy: {ta}, context_relevance: {cr}\n"
        f"Reason: {e.get('reasoning', '')}"
    )


def _build_judge_prompt() -> str:
    """Return base prompt, augmented with few-shot examples if the file exists."""
    base = _JUDGE_SYSTEM_PROMPT_BASE
    if _FEW_SHOT_PATH.exists():
        try:
            examples = json.loads(_FEW_SHOT_PATH.read_text(encoding="utf-8"))
            shots = "\n\n---\n".join(_format_example(e) for e in examples[:3])
            return (
                base
                + "\n\nCalibration examples (align your scoring to these expert judgments):\n\n"
                + shots
            )
        except Exception:
            pass
    return base


def _setup_mlflow() -> MlflowClient:
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", _FALLBACK_TRACKING_URI)
    mlflow.set_tracking_uri(tracking_uri)
    return MlflowClient()


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=20),
    retry=retry_if_exception_type(anthropic.APIError),
    reraise=True,
)
def _call_judge(question_text: str, primary_pillar: str, research_track: str, output_json: str) -> dict:
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        raise EnvironmentError("ANTHROPIC_API_KEY is not set.")
    client = anthropic.Anthropic(api_key=api_key)

    user_message = (
        f"Research question: {question_text}\n\n"
        f"Primary pillar: {primary_pillar}\n"
        f"Research track: {research_track}\n\n"
        f"Research output to evaluate:\n{output_json}\n\n"
        "Score this output using the criteria in the system prompt. "
        "Return ONLY the JSON object."
    )

    response = client.messages.create(
        model=_SYNTHESIS_MODEL,
        max_tokens=256,
        system=[
            {
                "type": "text",
                "text": _build_judge_prompt(),
                "cache_control": {"type": "ephemeral"},
            }
        ],
        messages=[{"role": "user", "content": user_message}],
    )

    raw = response.content[0].text.strip()
    if raw.startswith("```"):
        lines = raw.splitlines()
        raw = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:])
    return json.loads(raw)


def score_single_run(run_id: str, client: MlflowClient, force: bool = False) -> dict:
    """
    Score one MLflow run and patch the model scores back onto it.
    Returns a dict with run_id, scores, and delta (or {"skipped": True} if already scored).
    Pass force=True to re-score a run that already has model scores (used for calibration validation).
    """
    run = client.get_run(run_id)
    metrics = run.data.metrics

    if not force and "model_tradeoff_score" in metrics:
        return {"run_id": run_id, "skipped": True}

    params = run.data.params
    question_text = params.get("question_text", "")
    primary_pillar = params.get("primary_pillar", "")
    research_track = params.get("research_track", "")

    # Download the full research output artifact
    with tempfile.TemporaryDirectory() as tmp_dir:
        try:
            artifact_path = client.download_artifacts(run_id, "full_research_output.json", tmp_dir)
            output_json = Path(artifact_path).read_text(encoding="utf-8")
        except Exception as exc:
            raise RuntimeError(f"Could not download artifact for run {run_id}: {exc}") from exc

    scores = _call_judge(question_text, primary_pillar, research_track, output_json)

    tradeoff_score = float(scores["tradeoff_accuracy"])
    relevance_score = float(scores["context_relevance"])

    client.log_metric(run_id, "model_tradeoff_score", tradeoff_score, step=0)
    client.log_metric(run_id, "model_relevance_score", relevance_score, step=0)

    # Compute human-model delta if the human tradeoff score is available
    new_delta = None
    if "tradeoff_accuracy_score" in metrics:
        human_norm = (metrics["tradeoff_accuracy_score"] - 1) / 4.0
        new_delta = abs(human_norm - tradeoff_score)
        client.log_metric(run_id, "human_model_delta", new_delta, step=0)

    return {
        "run_id": run_id,
        "tradeoff_accuracy": tradeoff_score,
        "context_relevance": relevance_score,
        "reasoning": scores.get("reasoning", ""),
        "delta": new_delta,
        "skipped": False,
    }


def run_batch_judge(
    experiment_name: str = _EXPERIMENT_NAME,
    rescore_top: int = 0,
) -> list[dict]:
    """
    Score all unscored runs in the experiment. Prints progress to stdout.
    If rescore_top > 0, re-scores the top N highest-delta runs with force=True
    (useful for validating calibration improvements after updating the judge prompt).
    Returns list of result dicts.
    """
    client = _setup_mlflow()
    exp = client.get_experiment_by_name(experiment_name)
    if exp is None:
        raise ValueError(f"Experiment '{experiment_name}' not found in MLflow.")

    runs = client.search_runs([exp.experiment_id], max_results=1000)

    if rescore_top > 0:
        scored = [r for r in runs if "human_model_delta" in r.data.metrics]
        target_runs = sorted(
            scored,
            key=lambda r: -r.data.metrics.get("human_model_delta", 0),
        )[:rescore_top]
        print(f"Re-scoring top {len(target_runs)} highest-delta runs (force=True)...")
        force = True
    else:
        target_runs = [r for r in runs if "model_tradeoff_score" not in r.data.metrics]
        print(f"Found {len(runs)} total runs, {len(target_runs)} unscored.")
        if not target_runs:
            print("Nothing to score.")
            return []
        force = False

    results = []
    for i, run in enumerate(target_runs, 1):
        short_id = run.info.run_id[:8]
        q_id = run.data.params.get("question_id", "?")
        old_delta = run.data.metrics.get("human_model_delta", None)
        delta_str = f"  old_delta={old_delta:.3f}" if old_delta is not None else ""
        print(f"[{i:>3}/{len(target_runs)}] {q_id} ({short_id}){delta_str}...", end=" ", flush=True)
        try:
            result = score_single_run(run.info.run_id, client, force=force)
            results.append(result)
            ta = result.get("tradeoff_accuracy", 0)
            cr = result.get("context_relevance", 0)
            new_delta = result.get("delta")
            if new_delta is not None and old_delta is not None:
                improvement = old_delta - new_delta
                direction = "(-)" if improvement > 0 else "(+)"
                print(f"tradeoff={ta:.2f}  relevance={cr:.2f}  new_delta={new_delta:.3f} {direction}{abs(improvement):.3f}")
            else:
                print(f"tradeoff={ta:.2f}  relevance={cr:.2f}")
        except Exception as exc:
            print(f"FAILED - {exc}")
            results.append({"run_id": run.info.run_id, "error": str(exc)})

    ok = sum(1 for r in results if not r.get("skipped") and "error" not in r)
    print(f"\nDone. {ok}/{len(target_runs)} runs scored successfully.")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LLM-as-judge scorer for Policy Planning Copilot")
    parser.add_argument(
        "--rescore-top",
        type=int,
        default=0,
        metavar="N",
        help="Re-score top N highest-delta runs with force=True (calibration validation)",
    )
    args = parser.parse_args()
    run_batch_judge(rescore_top=args.rescore_top)
