"""
Run once to produce policy_planning_copilot/question_gen/questions.json.

Usage:
    python -m policy_planning_copilot.question_gen.generator

Requires ANTHROPIC_API_KEY in environment or .env file.
"""

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal, Optional

import anthropic
from dotenv import load_dotenv
from pydantic import BaseModel, Field, ValidationError
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn

from policy_planning_copilot.schemas.mission import MissionPillar
from policy_planning_copilot.question_gen.prompts import (
    SYSTEM_PROMPT,
    GENERATION_USER_PROMPT,
    GAP_FILL_USER_PROMPT_TEMPLATE,
    QUESTION_CATEGORIES,
    QUESTION_ITEM_SCHEMA,
)

load_dotenv()
import io
console = Console(file=io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8"), highlight=False)

OUTPUT_PATH = Path(__file__).parent / "questions.json"
MODEL = "claude-opus-4-7"
MAX_TOKENS = 20000


# ── Internal schema used only in this module ──────────────────────────────────

class QuestionItem(BaseModel):
    question_id: str
    question_text: str = Field(..., min_length=20)
    primary_category: str
    primary_pillar: MissionPillar
    clashing_pillars: list[MissionPillar] = Field(..., min_length=1)
    suggested_track: Literal["fast", "deep"]
    difficulty: Literal["low", "medium", "high"]

    def model_post_init(self, __context) -> None:
        if self.primary_pillar in self.clashing_pillars:
            raise ValueError(
                f"primary_pillar '{self.primary_pillar}' must not appear in clashing_pillars."
            )


# ── Claude client ─────────────────────────────────────────────────────────────

def _make_client() -> anthropic.Anthropic:
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        console.print("[red]ERROR:[/red] ANTHROPIC_API_KEY not set. Edit .env and re-run.")
        sys.exit(1)
    return anthropic.Anthropic(api_key=api_key)


def _call_claude(client: anthropic.Anthropic, user_prompt: str) -> str:
    """Single Claude call with prompt caching on the system block."""
    response = client.messages.create(
        model=MODEL,
        max_tokens=MAX_TOKENS,
        system=[
            {
                "type": "text",
                "text": SYSTEM_PROMPT,
                "cache_control": {"type": "ephemeral"},
            }
        ],
        messages=[{"role": "user", "content": user_prompt}],
    )
    return response.content[0].text


# ── Parsing & validation ──────────────────────────────────────────────────────

def _parse_questions(raw_text: str) -> list[dict]:
    """Extract the JSON array from Claude's response."""
    text = raw_text.strip()
    # Strip markdown fences if present
    if text.startswith("```"):
        lines = text.splitlines()
        text = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:])

    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Claude returned invalid JSON: {exc}\n\nRaw text:\n{text[:500]}") from exc

    if isinstance(parsed, dict) and "questions" in parsed:
        return parsed["questions"]
    if isinstance(parsed, list):
        return parsed
    raise ValueError(f"Unexpected JSON structure: expected {{questions: [...]}} or [...], got {type(parsed)}")


def _validate_questions(raw_items: list[dict]) -> tuple[list[QuestionItem], list[str]]:
    """Validate each item against QuestionItem schema. Returns (valid, errors)."""
    valid: list[QuestionItem] = []
    errors: list[str] = []
    for i, item in enumerate(raw_items):
        try:
            valid.append(QuestionItem.model_validate(item))
        except ValidationError as exc:
            errors.append(f"Item {i} ({item.get('question_id', '?')}): {exc.error_count()} error(s) — {exc.errors()[0]['msg']}")
    return valid, errors


def _find_missing_categories(items: list[QuestionItem]) -> list[str]:
    covered = {q.primary_category for q in items}
    return [c for c in QUESTION_CATEGORIES if c not in covered]


# ── Renumbering ───────────────────────────────────────────────────────────────

def _renumber(items: list[QuestionItem]) -> list[QuestionItem]:
    renumbered = []
    for i, q in enumerate(items, start=1):
        data = q.model_dump()
        data["question_id"] = f"Q-{i:03d}"
        renumbered.append(QuestionItem.model_validate(data))
    return renumbered


# ── Main generation flow ──────────────────────────────────────────────────────

def generate(target: int = 100) -> list[QuestionItem]:
    client = _make_client()

    with Progress(SpinnerColumn(), TextColumn("{task.description}"), console=console) as progress:

        # ── Step 1: initial generation ─────────────────────────────────────
        task = progress.add_task("Calling Claude for initial 100 questions…", total=None)
        raw_text = _call_claude(client, GENERATION_USER_PROMPT)
        progress.update(task, description="Parsing and validating…")

        raw_items = _parse_questions(raw_text)
        questions, errors = _validate_questions(raw_items)

        if errors:
            console.print(f"[yellow]Warning:[/yellow] {len(errors)} item(s) failed validation and were dropped.")
            for e in errors[:5]:
                console.print(f"  • {e}")

        console.print(f"[green]✓[/green] Initial generation: {len(questions)} valid questions.")

        # ── Step 2: detect and fill category gaps ─────────────────────────
        missing = _find_missing_categories(questions)
        if missing:
            console.print(f"[yellow]Gap fill needed:[/yellow] {len(missing)} missing categories: {missing}")
            progress.update(task, description="Filling category gaps…")

            gap_prompt = GAP_FILL_USER_PROMPT_TEMPLATE.format(
                missing_categories=", ".join(missing),
                count=len(missing) * 2,
                QUESTION_ITEM_SCHEMA=QUESTION_ITEM_SCHEMA,
            )
            gap_raw = _call_claude(client, gap_prompt)
            gap_items = _parse_questions(gap_raw)
            gap_questions, gap_errors = _validate_questions(gap_items)

            if gap_errors:
                console.print(f"[yellow]Warning:[/yellow] {len(gap_errors)} gap-fill item(s) dropped.")

            questions.extend(gap_questions)
            still_missing = _find_missing_categories(questions)
            if still_missing:
                console.print(f"[red]Warning:[/red] Categories still missing after gap fill: {still_missing}")
            else:
                console.print(f"[green]✓[/green] All 15 categories covered.")

        # ── Step 3: trim or pad to target ─────────────────────────────────
        if len(questions) > target:
            questions = questions[:target]
        elif len(questions) < target:
            console.print(f"[yellow]Warning:[/yellow] Only {len(questions)} questions generated (target {target}).")

        questions = _renumber(questions)
        progress.update(task, completed=True, description=f"Done — {len(questions)} questions ready.")

    return questions


def write_output(questions: list[QuestionItem]) -> Path:
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model": MODEL,
        "total": len(questions),
        "categories_covered": sorted({q.primary_category for q in questions}),
        "questions": [q.model_dump(mode="json") for q in questions],
    }
    OUTPUT_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return OUTPUT_PATH


if __name__ == "__main__":
    console.rule("[bold blue]PUB Research Copilot — Question Generator")
    questions = generate()
    out = write_output(questions)
    console.print(f"\n[bold green]Success![/bold green] {len(questions)} questions written to [cyan]{out}[/cyan]")

    # Coverage summary
    from collections import Counter
    cat_counts = Counter(q.primary_category for q in questions)
    console.print("\nCategory distribution:")
    for cat in QUESTION_CATEGORIES:
        count = cat_counts.get(cat, 0)
        bar = "█" * count
        status = "[green]✓[/green]" if count > 0 else "[red]✗[/red]"
        console.print(f"  {status} {cat:<45} {bar} ({count})")
