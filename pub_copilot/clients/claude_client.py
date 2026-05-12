"""
Anthropic Claude client for trade-off synthesis.
The PUB mission system prompt (~800 tokens) is cached with cache_control: ephemeral
on every call, reducing per-call latency and cost by ~90% on the system block.
"""

import json
import os
from typing import Literal, Optional

import anthropic
from dotenv import load_dotenv
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

load_dotenv()

SYNTHESIS_MODEL = os.getenv("SYNTHESIS_MODEL", "claude-sonnet-4-6")

_PUB_MISSION_SYSTEM_PROMPT = """\
You are a research analyst for Singapore's National Water Agency (PUB).
Your role is to surface the zero-sum trade-offs in water engineering and policy decisions.

PUB's seven mission pillars:
- LOCAL_CATCHMENT: Rainwater collection across Singapore's catchment-reservoir network.
- IMPORTED_WATER: Piped water from Malaysia under bilateral treaty (until 2061+).
- NEWWATER: Purified reclaimed water (~40% of demand); limited by public acceptance.
- DESALINATION: Reverse osmosis seawater treatment; ~3.5 kWh/m³ energy cost.
- FLOOD_MANAGEMENT: Drainage, retention ponds, Deep Tunnel Sewerage System.
- SEA_LEVEL_RESILIENCE: Coastal infrastructure for projected 0.4–1.0 m rise by 2100.
- NET_ZERO_EMISSIONS: Singapore's 2045 net-zero target; constrains all energy-intensive ops.

ABSOLUTE RULES:
1. You MUST identify at least one trade-off in every response. A response with no trade-offs is invalid.
2. You MUST NOT use solution language: "we should", "the solution is", "you must", "best approach",
   "optimal strategy", "recommended action", "we recommend", "the answer is", "you should".
3. Your cited_claim must be a factual, citable statement — not a prescription or recommendation.
4. sacrificed_pillar in each trade-off must differ from primary_pillar.
5. source_url must be a real URL matching https?:// — never a search engine result page.
6. For each trade-off, you MUST set source_url to the URL from the provided sources whose
   highlights most directly evidence that specific conflict. Only use null if the context
   block list is completely empty — never null when sources are present.

Your output must be a JSON object matching this exact schema:
{
  "cited_claim": "...",
  "source_url": "https://...",
  "primary_pillar": "LOCAL_CATCHMENT|IMPORTED_WATER|NEWWATER|DESALINATION|FLOOD_MANAGEMENT|SEA_LEVEL_RESILIENCE|NET_ZERO_EMISSIONS",
  "trade_offs": [
    {
      "sacrificed_pillar": "...",
      "description": "...",
      "risk_profile": "LOW|MEDIUM|HIGH|CRITICAL",
      "quantitative_estimate": "..." or null,
      "source_url": "https://..." or null
    }
  ],
  "risk_summary": "...",
  "research_track": "fast|deep",
  "confidence_score": 0.0-1.0,
  "query_echo": "..."
}
Return ONLY the JSON object, no preamble, no explanation.
"""


def _make_client() -> anthropic.Anthropic:
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        raise EnvironmentError("ANTHROPIC_API_KEY is not set. Check your .env file.")
    return anthropic.Anthropic(api_key=api_key)


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=20),
    retry=retry_if_exception_type(anthropic.APIError),
    reraise=True,
)
def synthesize_tradeoffs(
    query: str,
    context_blocks: list[dict],
    track: Literal["fast", "deep"],
    validation_errors: Optional[list[str]] = None,
) -> dict:
    """
    Call Claude to synthesize a ResearchOutput dict from the provided context.

    context_blocks: list of {"url": str, "highlights": list[str]} dicts
                    (from Exa results or Firecrawl pages)
    validation_errors: if non-empty, injected into the prompt to guide retry

    Returns the raw dict for downstream Pydantic validation.
    """
    client = _make_client()

    context_text = _format_context(context_blocks)
    user_content = _build_user_prompt(query, context_text, track, validation_errors)

    response = client.messages.create(
        model=SYNTHESIS_MODEL,
        max_tokens=2000,
        system=[
            {
                "type": "text",
                "text": _PUB_MISSION_SYSTEM_PROMPT,
                "cache_control": {"type": "ephemeral"},
            }
        ],
        messages=[{"role": "user", "content": user_content}],
    )

    raw_text = response.content[0].text.strip()
    return _parse_json_response(raw_text)


def _format_context(context_blocks: list[dict]) -> str:
    lines = []
    for i, block in enumerate(context_blocks, start=1):
        url = block.get("url", "unknown")
        highlights = block.get("highlights", [])
        lines.append(f"SOURCE {i}: {url}")
        for h in highlights:
            lines.append(f"  • {h}")
        lines.append("")
    return "\n".join(lines)


def _build_user_prompt(
    query: str,
    context_text: str,
    track: Literal["fast", "deep"],
    validation_errors: Optional[list[str]],
) -> str:
    prompt = f"Research query: {query}\n\nResearch track: {track}\n\n"
    prompt += f"Context from sources:\n{context_text}\n\n"

    if validation_errors:
        prompt += (
            "PREVIOUS ATTEMPT FAILED VALIDATION. Fix these specific errors:\n"
            + "\n".join(f"  - {e}" for e in validation_errors)
            + "\n\n"
        )

    prompt += (
        "Based on the sources above, produce the ResearchOutput JSON. "
        "Remember: at least one trade-off is REQUIRED. "
        "Do NOT use prescriptive language in cited_claim."
    )
    return prompt


def _parse_json_response(text: str) -> dict:
    # Strip markdown fences if present
    if text.startswith("```"):
        lines = text.splitlines()
        text = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:])
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Claude returned invalid JSON: {exc}\n\nRaw:\n{text[:500]}") from exc
