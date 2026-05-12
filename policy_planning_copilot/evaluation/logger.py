"""
MLflow evaluation logger for the PUB Research Copilot.
Logs human scores, metadata, and full research output as structured MLflow runs.
"""

import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import mlflow
from dotenv import load_dotenv

from policy_planning_copilot.schemas.mission import ResearchOutput
from policy_planning_copilot.schemas.evaluation import EvaluationPayload

_ENV_PATH = Path(__file__).resolve().parents[2] / ".env"
load_dotenv(dotenv_path=_ENV_PATH, override=True)

_EXPERIMENT_NAME = "pub_research_alignment"
_MAX_PARAM_LENGTH = 500  # MLflow truncates params at 500 chars

_FALLBACK_TRACKING_URI = "sqlite:///C:/Users/allti/AppData/Local/pub_copilot/mlruns.db"


def _ensure_experiment(experiment_name: str) -> str:
    """Create experiment if it does not exist. Returns experiment_id."""
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", _FALLBACK_TRACKING_URI)
    mlflow.set_tracking_uri(tracking_uri)

    experiment = mlflow.get_experiment_by_name(experiment_name)
    if experiment is None:
        return mlflow.create_experiment(experiment_name)
    return experiment.experiment_id


def log_research_evaluation(
    payload: EvaluationPayload,
    research_output: ResearchOutput,
    experiment_name: str = _EXPERIMENT_NAME,
) -> str:
    """
    Start an MLflow run, log params / metrics / artifacts, end the run.
    Returns the MLflow run_id string.
    """
    _ensure_experiment(experiment_name)

    with mlflow.start_run(experiment_id=mlflow.get_experiment_by_name(experiment_name).experiment_id) as run:
        run_id = run.info.run_id

        # ── Params (static metadata, logged once) ──────────────────────────
        mlflow.log_params({
            "question_id": payload.question_id,
            "question_text": payload.question_text[:_MAX_PARAM_LENGTH],
            "research_track": payload.research_track,
            "primary_pillar": payload.primary_pillar,
            "source_url": payload.source_url[:_MAX_PARAM_LENGTH],
            "trade_off_count": str(payload.trade_off_count),
            "cited_claim": payload.cited_claim[:_MAX_PARAM_LENGTH],
            "model_used": os.getenv("SYNTHESIS_MODEL", "claude-sonnet-4-6"),
            "run_id_payload": payload.run_id,
        })

        # ── Metrics (numeric values) ────────────────────────────────────────
        metrics: dict[str, float] = {}

        if payload.tradeoff_accuracy_score is not None:
            metrics["tradeoff_accuracy_score"] = float(payload.tradeoff_accuracy_score)

        if payload.context_relevance_score is not None:
            metrics["context_relevance_score"] = float(payload.context_relevance_score)

        if payload.model_tradeoff_score is not None:
            metrics["model_tradeoff_score"] = payload.model_tradeoff_score

        if payload.model_relevance_score is not None:
            metrics["model_relevance_score"] = payload.model_relevance_score

        # Human-model calibration delta (only if both are present)
        if (
            payload.tradeoff_accuracy_score is not None
            and payload.model_tradeoff_score is not None
        ):
            # Normalise human score to 0-1 for comparison
            human_normalised = (payload.tradeoff_accuracy_score - 1) / 4.0
            metrics["human_model_delta"] = abs(human_normalised - payload.model_tradeoff_score)

        if metrics:
            mlflow.log_metrics(metrics)

        # ── Artifacts ──────────────────────────────────────────────────────
        with tempfile.TemporaryDirectory() as tmp_dir:
            # full_research_output.json
            output_path = Path(tmp_dir) / "full_research_output.json"
            output_path.write_text(
                research_output.model_dump_json(indent=2),
                encoding="utf-8",
            )
            mlflow.log_artifact(str(output_path))

            # evaluator_notes.txt
            if payload.evaluator_notes:
                notes_path = Path(tmp_dir) / "evaluator_notes.txt"
                notes_path.write_text(payload.evaluator_notes, encoding="utf-8")
                mlflow.log_artifact(str(notes_path))

    return run_id


def get_evaluated_question_ids() -> set[str]:
    """Return the set of question_ids that have a completed evaluation run in MLflow."""
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", _FALLBACK_TRACKING_URI)
    mlflow.set_tracking_uri(tracking_uri)
    client = mlflow.tracking.MlflowClient()
    try:
        exp = client.get_experiment_by_name(_EXPERIMENT_NAME)
        if exp is None:
            return set()
        runs = client.search_runs(
            experiment_ids=[exp.experiment_id],
            max_results=1000,
        )
        return {r.data.params["question_id"] for r in runs if "question_id" in r.data.params}
    except Exception:
        return set()
