"""
PUB Research Copilot — Terminal Evaluator
Run: .venv/Scripts/python.exe eval_cli.py [--start N]
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

# Force UTF-8 output so emoji render correctly on all terminals
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

import argparse
import asyncio
import json
import time
import uuid
from datetime import datetime, timezone

from rich.console import Console
from rich.rule import Rule

from policy_planning_copilot.graph.build import compiled_graph
from policy_planning_copilot.schemas.mission import ResearchOutput
from policy_planning_copilot.schemas.evaluation import EvaluationPayload
from policy_planning_copilot.evaluation.logger import log_research_evaluation

QUESTIONS_PATH = Path(__file__).parent / "policy_planning_copilot" / "question_gen" / "questions.json"

_RISK_COLOUR = {"LOW": "green", "MEDIUM": "yellow", "HIGH": "dark_orange", "CRITICAL": "red"}
_RISK_DOT    = {"LOW": "🟢",    "MEDIUM": "🟡",     "HIGH": "🟠",          "CRITICAL": "🔴"}

console = Console(width=72, legacy_windows=False)


# ── Data ───────────────────────────────────────────────────────────────────────

def load_questions() -> list[dict]:
    data = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))
    return data.get("questions", [])


# ── Research ───────────────────────────────────────────────────────────────────

def run_research(query: str, track_override: str | None) -> dict:
    return asyncio.run(compiled_graph.ainvoke({
        "raw_query": query,
        "selected_track": track_override,
        "exa_raw_results": [],
        "crawl_urls": [],
        "crawl_highlights": [],
        "validation_errors": [],
        "retry_count": 0,
        "max_retries": 3,
    }))


# ── Display ────────────────────────────────────────────────────────────────────

def display_question(q: dict, idx: int, total: int) -> None:
    console.print()
    difficulty = q.get("difficulty", "").upper()
    category   = q.get("primary_category", "").replace("_", " ")
    clashing   = " · ".join(p.replace("_", " ") for p in q.get("clashing_pillars", []))
    console.rule(
        f"[bold cyan]{q['question_id']}[/]  ({idx}/{total})  "
        f"[yellow]{difficulty}[/]  [dim]{category}[/]",
        style="cyan",
    )
    console.print()
    console.print(q["question_text"], width=70)
    if clashing:
        console.print(f"[dim]vs {clashing}[/]")
    console.print()


def display_output(output: ResearchOutput, elapsed: float) -> None:
    track = output.research_track.upper()
    conf  = f"{output.confidence_score:.0%}"
    console.print(f"[dim]Track: {track}  ·  Confidence: {conf}  ·  {elapsed:.1f}s[/]")
    console.print()

    # Cited claim
    console.rule("[bold]Cited Claim[/]", style="blue")
    console.print(f'[italic]"{output.cited_claim}"[/]', width=70)
    url = output.source_url
    console.print(f"[blue]🔗 {url[:68]}{'…' if len(url) > 68 else ''}[/]")
    console.print()

    # Trade-offs
    n = len(output.trade_offs)
    console.rule(f"[bold]Trade-Offs ({n})[/]", style="blue")
    for i, t in enumerate(output.trade_offs, 1):
        risk   = t.risk_profile.value
        pillar = t.sacrificed_pillar.value.replace("_", " ")
        colour = _RISK_COLOUR.get(risk, "white")
        dot    = _RISK_DOT.get(risk, "⚪")
        console.print(f"{dot} [bold {colour}]{risk:<8}[/]  [cyan]{pillar}[/]")
        console.print(f"   {t.description}", width=70)
        if t.quantitative_estimate:
            console.print(f"   [dim]Est: {t.quantitative_estimate}[/]")
        if t.source_url:
            src = t.source_url
            console.print(f"   [blue dim]🔗 {src[:63]}{'…' if len(src) > 63 else ''}[/]")
        console.print()

    # Risk summary
    console.rule("[bold]Risk Summary[/]", style="blue")
    console.print(output.risk_summary, width=70)
    console.print()


# ── Scoring ────────────────────────────────────────────────────────────────────

def collect_scores() -> tuple[int, int, str | None]:
    console.rule("[bold green]Your Evaluation[/]", style="green")

    def prompt_score(label: str) -> int:
        while True:
            raw = console.input(f"[bold]{label} [1-5]:[/] ").strip()
            try:
                v = int(raw)
                if 1 <= v <= 5:
                    return v
            except ValueError:
                pass
            console.print("[red]  Enter a number 1–5[/]")

    ts    = prompt_score("Trade-off accuracy")
    rs    = prompt_score("Context relevance ")
    notes = console.input("[bold]Notes[/] [dim](Enter to skip):[/] ").strip() or None
    return ts, rs, notes


def submit_evaluation(
    q: dict,
    output: ResearchOutput,
    ts: int,
    rs: int,
    notes: str | None,
) -> str:
    payload = EvaluationPayload(
        run_id=str(uuid.uuid4()),
        question_id=q["question_id"],
        question_text=q["question_text"],
        research_track=output.research_track,
        primary_pillar=output.primary_pillar.value,
        trade_off_count=len(output.trade_offs),
        cited_claim=output.cited_claim,
        source_url=output.source_url,
        risk_summary=output.risk_summary,
        tradeoff_accuracy_score=ts,
        context_relevance_score=rs,
        evaluator_notes=notes,
        evaluated_at=datetime.now(timezone.utc),
    )
    return log_research_evaluation(payload, output)


# ── Main loop ──────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="PUB Research Copilot — Terminal Evaluator"
    )
    parser.add_argument(
        "--start", type=int, default=1, metavar="N",
        help="Start from question N (1-indexed, default: 1)",
    )
    args = parser.parse_args()

    console.print()
    console.rule(
        "[bold cyan]💧 PUB Research Copilot — Terminal Evaluator[/]",
        style="cyan",
    )
    console.print(
        "[dim]Scores logged to MLflow  ·  Ctrl-C to pause[/]",
        justify="center",
    )
    console.print()

    questions = load_questions()
    if not questions:
        console.print("[red]questions.json not found. Run the generator first.[/]")
        return

    total      = len(questions)
    start_idx  = max(1, min(args.start, total)) - 1  # 0-indexed
    queue      = questions[start_idx:]

    console.print(
        f"[green]{total} questions loaded.[/]  "
        f"Starting from [bold]{questions[start_idx]['question_id']}[/]  "
        f"({total - start_idx} remaining)."
    )
    console.print("[dim]After each result:  Enter=next  r=re-run  s=skip  q=quit[/]")

    for offset, q in enumerate(queue):
        idx = start_idx + offset + 1
        track_override = q.get("suggested_track")  # "fast" | "deep" | None

        while True:  # re-run loop for this question
            display_question(q, idx, total)

            # Run research
            t0             = time.monotonic()
            state          = None
            research_error = None
            try:
                with console.status(
                    f"[cyan]Running research[/] "
                    f"[dim](track: {track_override or 'auto'})[/]…",
                    spinner="dots",
                ):
                    state = run_research(q["question_text"], track_override)
            except Exception as exc:
                research_error = str(exc)

            elapsed = time.monotonic() - t0

            if research_error:
                console.print(f"[red]Research error:[/] {research_error}")
                action = console.input("[dim]r=retry  s=skip  q=quit:[/] ").strip().lower()
                if action == "q":
                    return
                elif action == "s":
                    break
                else:
                    continue

            output: ResearchOutput | None = (state or {}).get("validated_output")

            if output is None:
                errors = (state or {}).get("validation_errors", [])
                console.print("[red]No valid output after retries.[/]")
                for e in errors:
                    console.print(f"  [dim]{e}[/]")
                action = console.input("[dim]r=retry  s=skip  q=quit:[/] ").strip().lower()
                if action == "q":
                    return
                elif action == "s":
                    break
                else:
                    continue

            display_output(output, elapsed)

            # Scores
            try:
                ts, rs, notes = collect_scores()
            except KeyboardInterrupt:
                console.print("\n[yellow]Paused. Progress saved up to last question.[/]")
                return

            # Log to MLflow
            try:
                mlflow_run_id = submit_evaluation(q, output, ts, rs, notes)
                console.print(
                    f"\n[bold green]✓ Logged[/]  "
                    f"run_id: [dim]{mlflow_run_id}[/]"
                )
            except Exception as exc:
                console.print(f"[red]MLflow logging failed:[/] {exc}")
                console.print("[yellow]Scores NOT saved — continuing.[/]")

            # Next action
            console.print()
            action = console.input(
                "[dim]Enter[/]=next  [dim]r[/]=re-run  [dim]s[/]=skip  [dim]q[/]=quit  › "
            ).strip().lower()

            if action == "q":
                console.print("\n[cyan]Session ended. See you next time![/]")
                return
            elif action == "r":
                continue  # re-run same question
            else:
                break     # advance (Enter or s)

    console.print()
    console.rule("[bold green]All questions evaluated![/]", style="green")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        console.print("\n[yellow]Interrupted. See you next time![/]")
