"""
PUB Industrial Research Copilot — Streamlit Dashboard (Redesigned)
"""

import sys
from pathlib import Path as _Path
from dotenv import load_dotenv as _load_dotenv

# Ensure project root is on sys.path when launched via `streamlit run` directly
_project_root = str(_Path(__file__).resolve().parents[2])
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

# Load .env from project root regardless of working directory
_load_dotenv(_Path(__file__).resolve().parents[2] / ".env", override=True)

import asyncio
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

import altair as _alt
import nest_asyncio
import streamlit as st
import streamlit.components.v1 as components

from policy_planning_copilot.graph.build import compiled_graph
from policy_planning_copilot.schemas.mission import ResearchOutput
from policy_planning_copilot.schemas.evaluation import EvaluationPayload
from policy_planning_copilot.evaluation.logger import log_research_evaluation

nest_asyncio.apply()

QUESTIONS_PATH = Path(__file__).parent.parent / "question_gen" / "questions.json"
SESSION_CACHE_PATH = Path(__file__).parent / "last_session.json"

_RISK_HEX = {
    "LOW": "#22C55E",
    "MEDIUM": "#F59E0B",
    "HIGH": "#F97316",
    "CRITICAL": "#EF4444",
}
_RISK_ICON = {"LOW": "🟢", "MEDIUM": "🟡", "HIGH": "🟠", "CRITICAL": "🔴"}

_SCORE_LABELS = {
    1: "Poor — key conflicts missed",
    2: "Partial — some trade-offs identified",
    3: "Adequate — main conflicts captured",
    4: "Good — nuanced and accurate",
    5: "Excellent — comprehensive & precise",
}

_TRACK_INFO = {
    "Auto": (
        "⚡ Auto-routing",
        "Analyses query length and keywords to decide the right track. "
        "Short or factual queries → Exa (~450 ms). Long, comparative, or "
        "multi-source queries → Firecrawl (5–30 s).",
        None,
    ),
    "Fast — Exa": (
        "🔍 Exa Neural Search",
        "Sub-200 ms semantic retrieval from live web sources. Best for "
        "single-pillar lookups, factual trade-off checks, and real-time queries.",
        "fast",
    ),
    "Deep — Firecrawl": (
        "🕸️ Firecrawl Deep Crawl",
        "Async multi-step crawl across up to 5 pages (5–30 s). Best for "
        "cross-pillar synthesis, trend analysis, and complex engineering "
        "scenarios requiring multiple sources.",
        "deep",
    ),
}

_ALL_CATEGORIES = [
    "All categories",
    "local_catchment_vs_net_zero",
    "desalination_vs_net_zero",
    "newwater_vs_public_acceptance",
    "imported_water_vs_geopolitical_risk",
    "flood_management_vs_sea_level",
    "sea_level_vs_desalination_siting",
    "solar_on_reservoirs_multi_pillar",
    "flash_flood_prediction_ai",
    "deep_tunnel_sewerage_capacity",
    "reservoir_drawdown_drought",
    "water_price_equity",
    "climate_model_uncertainty",
    "emergency_supply_chain",
    "cross_ministry_coordination",
    "net_zero_2045_pathway",
]

# ── Page config ────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Policy Planning Copilot",
    page_icon="💧",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS injection ──────────────────────────────────────────────────────────────

st.markdown("""
<style>
/* Page background */
.stApp { background-color: #F0F6FB; }

/* Sidebar — dark navy */
[data-testid="stSidebar"] {
    background-color: #0A1628 !important;
}
[data-testid="stSidebar"] * {
    color: #E8F4FD !important;
}
[data-testid="stSidebar"] .stMarkdown p,
[data-testid="stSidebar"] .stMarkdown span,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] .stCaption {
    color: #A8D4F0 !important;
}
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
    color: #FFFFFF !important;
}
[data-testid="stSidebar"] hr {
    border-color: #1E3A5F !important;
}

/* Sidebar selectbox and radio */
[data-testid="stSidebar"] .stSelectbox select,
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] {
    color: #E8F4FD !important;
}

/* Primary buttons */
.stButton > button[kind="primary"] {
    background-color: #0066CC !important;
    color: white !important;
    border: none !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
    padding: 0.6rem 1.5rem !important;
    transition: background-color 0.2s ease !important;
}
.stButton > button[kind="primary"]:hover {
    background-color: #0052A3 !important;
}

/* Secondary buttons */
.stButton > button[kind="secondary"] {
    border-radius: 8px !important;
    font-weight: 500 !important;
}

/* Metric cards */
[data-testid="metric-container"] {
    background: white;
    border: 1px solid #E2EDF6;
    border-radius: 10px;
    padding: 1rem !important;
    box-shadow: 0 1px 3px rgba(0,0,0,0.06);
}
[data-testid="stMetricValue"] > div {
    color: #0A1628 !important;
    font-weight: 700 !important;
    font-size: 1.4rem !important;
}
[data-testid="stMetricLabel"] > div {
    color: #475569 !important;
    font-size: 0.72rem !important;
    font-weight: 600 !important;
    text-transform: uppercase !important;
    letter-spacing: 0.06em !important;
}

/* Expander styling */
.streamlit-expanderHeader {
    border-radius: 8px !important;
    font-weight: 500 !important;
}

/* Info / warning / success boxes */
[data-testid="stAlert"] {
    border-radius: 8px !important;
}

/* Text inputs and text areas */
.stTextArea textarea, .stTextInput input {
    border-radius: 8px !important;
    border-color: #CBD5E1 !important;
}

/* Divider */
hr {
    border-color: #E2EDF6 !important;
    margin: 1rem 0 !important;
}

/* Sidebar info boxes */
[data-testid="stSidebar"] [data-testid="stAlert"] {
    background-color: #1E3A5F !important;
    border-color: #2D5A8E !important;
}

/* Evaluation panel — force light background + readable text */
.main [data-testid="stVerticalBlockBorderWrapper"] {
    background-color: #FFFFFF !important;
    border-color: #E2EDF6 !important;
    border-radius: 10px !important;
}
.main [data-testid="stVerticalBlockBorderWrapper"] p,
.main [data-testid="stVerticalBlockBorderWrapper"] label,
.main [data-testid="stVerticalBlockBorderWrapper"] span,
.main [data-testid="stVerticalBlockBorderWrapper"] .stMarkdown,
.main [data-testid="stVerticalBlockBorderWrapper"] div[data-testid="stWidgetLabel"] p {
    color: #1A2332 !important;
}
.main [data-testid="stVerticalBlockBorderWrapper"] small,
.main [data-testid="stVerticalBlockBorderWrapper"] [data-testid="stCaptionContainer"] p {
    color: #64748B !important;
}
.main [data-testid="stVerticalBlockBorderWrapper"] textarea {
    background-color: #F8FAFC !important;
    color: #1A2332 !important;
    border-color: #CBD5E1 !important;
}

/* Horizontal score radio — numbered chips (main area only) */
.main div[data-testid="stRadio"] > div[role="radiogroup"] {
    gap: 0.4rem !important;
    flex-wrap: nowrap !important;
    align-items: flex-start !important;
}
.main div[data-testid="stRadio"] > div[role="radiogroup"] > label {
    border: 2px solid #CBD5E1 !important;
    border-radius: 8px !important;
    padding: 0.35rem 0.75rem 0.4rem !important;
    cursor: pointer !important;
    transition: border-color 0.15s, background 0.15s !important;
    font-weight: 600 !important;
    font-size: 0.95rem !important;
    min-width: 2.8rem !important;
    text-align: center !important;
    background: white !important;
    color: #475569 !important;
    display: flex !important;
    flex-direction: column !important;
    align-items: center !important;
}
.main div[data-testid="stRadio"] > div[role="radiogroup"] > label:has(input:checked) {
    border-color: #0066CC !important;
    background: #EFF6FF !important;
    color: #0066CC !important;
}
.main div[data-testid="stRadio"] > div[role="radiogroup"] > label > div:first-child {
    display: none !important;
}
/* Caption text inside each chip */
.main div[data-testid="stRadio"] > div[role="radiogroup"] > label > div:nth-child(3) {
    font-size: 0.6rem !important;
    font-weight: 500 !important;
    color: #94A3B8 !important;
    margin-top: 0.15rem !important;
    letter-spacing: 0.02em !important;
}
.main div[data-testid="stRadio"] > div[role="radiogroup"] > label:has(input:checked) > div:nth-child(3) {
    color: #6BA8E8 !important;
}

/* Sidebar track radio — light text on dark navy */
[data-testid="stSidebar"] div[data-testid="stRadio"] > div[role="radiogroup"] > label {
    border: none !important;
    background: transparent !important;
    color: #E8F4FD !important;
    padding: 0.2rem 0.4rem !important;
    font-weight: 500 !important;
    font-size: 0.9rem !important;
    min-width: auto !important;
    border-radius: 4px !important;
}
[data-testid="stSidebar"] div[data-testid="stRadio"] > div[role="radiogroup"] > label:has(input:checked) {
    background: #1E3A5F !important;
    color: #64B5F6 !important;
    border: none !important;
}
[data-testid="stSidebar"] div[data-testid="stRadio"] > div[role="radiogroup"] > label > div:first-child {
    display: none !important;
}

/* Evaluation matrix — HTML table radio styling */
#pub-eval-matrix input[type=radio] {
    cursor: pointer;
    accent-color: #0066CC;
}

/* ── Tab bar ──────────────────────────────────────────────────────────── */
.stTabs [data-baseweb="tab-list"] {
    gap: 0.25rem;
    border-bottom: 2px solid #D1E4F3;
    background: transparent;
}
.stTabs [data-baseweb="tab"] {
    color: #64748B !important;
    font-weight: 500 !important;
    font-size: 0.95rem !important;
    background: transparent !important;
    border-radius: 6px 6px 0 0 !important;
    padding: 0.55rem 1.1rem !important;
    border-bottom: 3px solid transparent !important;
}
.stTabs [data-baseweb="tab"]:hover {
    color: #0066CC !important;
    background: #E8F4FD !important;
}
.stTabs [aria-selected="true"] {
    color: #0066CC !important;
    font-weight: 700 !important;
    border-bottom: 3px solid #0066CC !important;
    background: transparent !important;
}
.stTabs [data-baseweb="tab-panel"] {
    padding-top: 1.25rem !important;
}

/* ── Main-area body text ──────────────────────────────────────────────── */
.main p,
.main span,
.main li,
.main .stMarkdown p,
.main .stMarkdown span {
    color: #1A2332 !important;
}
.main strong, .main b {
    color: #0A1628 !important;
}

/* ── Widget labels — selectbox, multiselect, toggle ──────────────────── */
.main [data-testid="stWidgetLabel"] p,
.main [data-testid="stWidgetLabel"] span,
.main label {
    color: #374151 !important;
    font-weight: 500 !important;
}

/* ── Caption text ─────────────────────────────────────────────────────── */
.main [data-testid="stCaptionContainer"] p,
.main .stCaption p {
    color: #64748B !important;
}

/* ── Dataframe table ──────────────────────────────────────────────────── */
[data-testid="stDataFrame"] th,
[data-testid="stDataFrame"] td,
[data-testid="stDataFrame"] .dvn-scroller * {
    color: #1A2332 !important;
}

/* ── Alert boxes in main area ─────────────────────────────────────────── */
.main [data-testid="stAlert"] p,
.main [data-testid="stAlert"] span {
    color: #1A2332 !important;
}

/* ── Selectbox / multiselect option text ──────────────────────────────── */
.main .stSelectbox div[data-baseweb="select"] span,
.main .stMultiSelect div[data-baseweb="select"] span {
    color: #1A2332 !important;
}
</style>
""", unsafe_allow_html=True)

# ── Data loading ───────────────────────────────────────────────────────────────

@st.cache_data
def load_questions() -> list[dict]:
    if not QUESTIONS_PATH.exists():
        return []
    data = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))
    return data.get("questions", [])


@st.cache_data(ttl=60)
def _get_evaluated_ids() -> set:
    from policy_planning_copilot.evaluation.logger import get_evaluated_question_ids
    return get_evaluated_question_ids()


def _load_saved_session() -> tuple[dict | None, dict | None]:
    if not SESSION_CACHE_PATH.exists():
        return None, None
    try:
        data = json.loads(SESSION_CACHE_PATH.read_text(encoding="utf-8"))
        output = ResearchOutput.model_validate(data["output"])
        return {"validated_output": output}, data["question"]
    except Exception:
        return None, None


# ── Session state init ─────────────────────────────────────────────────────────

if "q_index" not in st.session_state:
    st.session_state.q_index = 0
    _saved_state, _saved_q = _load_saved_session()
    if _saved_state is not None:
        st.session_state["last_result"] = _saved_state
        st.session_state["last_question"] = _saved_q
    # Resume from the first unevaluated question
    _evaluated = _get_evaluated_ids()
    if _evaluated:
        for _i, _q in enumerate(load_questions()):
            if _q.get("question_id") not in _evaluated:
                st.session_state.q_index = _i
                break
if "prev_category" not in st.session_state:
    st.session_state.prev_category = "All categories"


# ── Helpers ────────────────────────────────────────────────────────────────────

def _run_research(query: str, track_override: str | None) -> dict:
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


def _question_card_html(q: dict, idx: int, total: int) -> str:
    category = q.get("primary_category", "").replace("_", " ")
    difficulty = q.get("difficulty", "").upper()
    clashing = " · ".join(
        p.replace("_", " ") for p in q.get("clashing_pillars", [])
    )
    diff_colours = {"LOW": "#22C55E", "MEDIUM": "#F59E0B", "HIGH": "#EF4444"}
    diff_colour = diff_colours.get(difficulty, "#94A3B8")

    return f"""
<div style="
    background: #1E3A5F;
    border: 1px solid #2D5A8E;
    border-radius: 10px;
    padding: 1rem 1.25rem;
    margin: 0.5rem 0 0.75rem;
">
    <div style="
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 0.6rem;
    ">
        <span style="
            font-size: 0.7rem;
            font-weight: 700;
            color: #64B5F6;
            text-transform: uppercase;
            letter-spacing: 0.08em;
        ">{q['question_id']} &nbsp;·&nbsp; {idx + 1} of {total}</span>
        <span style="
            font-size: 0.65rem;
            font-weight: 600;
            color: {diff_colour};
            background: {diff_colour}22;
            padding: 0.15rem 0.5rem;
            border-radius: 20px;
        ">{difficulty}</span>
    </div>
    <div style="
        font-size: 0.875rem;
        color: #E8F4FD;
        line-height: 1.65;
        font-style: italic;
    ">"{q['question_text']}"</div>
    <div style="
        font-size: 0.7rem;
        color: #64B5F6;
        margin-top: 0.6rem;
        border-top: 1px solid #2D5A8E;
        padding-top: 0.5rem;
    ">
        <span style="opacity:0.7;">vs</span> {clashing}
    </div>
</div>
"""


def _active_query_html(q: dict) -> str:
    category = q.get("primary_category", "").replace("_", " ")
    difficulty = q.get("difficulty", "").upper()
    clashing = " · ".join(
        p.replace("_", " ") for p in q.get("clashing_pillars", [])
    )
    _qt_attr = q["question_text"].replace("&", "&amp;").replace('"', "&quot;")
    return f"""
<div id="active-query-card" data-query-text="{_qt_attr}" style="
    background: #EFF6FF;
    border-left: 4px solid #0066CC;
    padding: 1.1rem 1.5rem;
    border-radius: 0 10px 10px 0;
    margin-bottom: 1.25rem;
    box-shadow: 0 3px 12px rgba(0,102,204,0.12);
">
    <div style="
        font-size: 0.7rem;
        color: #0066CC;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        margin-bottom: 0.4rem;
    ">Active Research Query</div>
    <div style="
        font-size: 1rem;
        color: #1A2332;
        line-height: 1.65;
    ">{q['question_text']}</div>
    <div style="
        font-size: 0.72rem;
        color: #64748B;
        margin-top: 0.5rem;
    ">{category} &nbsp;·&nbsp; {difficulty} &nbsp;·&nbsp; {clashing}</div>
</div>
"""


def _tradeoff_card_html(idx: int, tradeoff) -> str:
    pillar = tradeoff.sacrificed_pillar.value
    risk = tradeoff.risk_profile.value
    colour = _RISK_HEX.get(risk, "#94A3B8")
    icon = _RISK_ICON.get(risk, "⚪")
    quant = (
        f'<div style="margin-top:0.6rem;">'
        f'<span style="background:#F0F4F8;border:1px solid #CBD5E1;'
        f'border-radius:6px;padding:0.2rem 0.6rem;font-size:0.78rem;'
        f'font-family:monospace;color:#374151;">'
        f'{tradeoff.quantitative_estimate}</span></div>'
        if tradeoff.quantitative_estimate else ""
    )
    src = tradeoff.source_url or ""
    source_link = (
        f'<div style="margin-top:0.6rem;font-size:0.78rem;">'
        f'<a href="{src}" target="_blank" '
        f'style="color:{colour};opacity:0.85;text-decoration:none;">'
        f'🔗 {src[:80]}{"…" if len(src) > 80 else ""}'
        f'</a></div>'
    ) if src else ""
    return f"""
<div style="
    border-left: 4px solid {colour};
    background: #FAFBFC;
    border: 1px solid #E8EDF3;
    border-left-width: 4px;
    border-left-color: {colour};
    padding: 1rem 1.25rem;
    border-radius: 0 10px 10px 0;
    margin-bottom: 0.8rem;
    box-shadow: 0 1px 3px rgba(0,0,0,0.04);
">
    <div style="
        font-weight: 600;
        color: {colour};
        font-size: 0.875rem;
        margin-bottom: 0.4rem;
    ">{icon} Trade-off {idx} &nbsp;—&nbsp; {pillar.replace('_', ' ')} sacrificed
        <span style="
            float:right;
            font-size:0.65rem;
            background:{colour}18;
            color:{colour};
            padding:0.15rem 0.5rem;
            border-radius:20px;
            font-weight:700;
        ">{risk}</span>
    </div>
    <div style="
        color: #374151;
        font-size: 0.875rem;
        line-height: 1.65;
    ">{tradeoff.description}</div>
    {quant}
    {source_link}
</div>
"""


def _render_research_output(output: ResearchOutput) -> None:
    # Metrics row
    c1, c2, c3 = st.columns(3)
    c1.metric("Primary Pillar", output.primary_pillar.value.replace("_", " "))
    c2.metric("Research Track", output.research_track.upper())
    c3.metric("Confidence", f"{output.confidence_score:.0%}")

    st.markdown("<div style='margin-top:1.25rem;'></div>", unsafe_allow_html=True)

    # Cited claim
    st.markdown("""
<div style="
    background:white;
    border:1px solid #E2EDF6;
    border-radius:10px;
    padding:1.25rem 1.5rem;
    margin-bottom:1rem;
    box-shadow:0 1px 3px rgba(0,0,0,0.05);
">
    <div style="font-size:0.7rem;font-weight:700;color:#0066CC;
                text-transform:uppercase;letter-spacing:0.08em;
                margin-bottom:0.5rem;">Cited Claim</div>
""" + f"""
    <div style="font-size:0.95rem;color:#1A2332;line-height:1.7;">{output.cited_claim}</div>
    <div style="margin-top:0.75rem;font-size:0.78rem;">
        <a href="{output.source_url}" target="_blank"
           style="color:#0066CC;text-decoration:none;">
            🔗 {output.source_url[:90]}{"…" if len(output.source_url)>90 else ""}
        </a>
    </div>
</div>
""", unsafe_allow_html=True)

    # Trade-off cards
    n = len(output.trade_offs)
    st.markdown(
        f"<h3 style='color:#0A1628;font-size:1.05rem;margin:1.25rem 0 0.75rem;'>"
        f"Identified Trade-Offs &nbsp;<span style='font-size:0.85rem;background:#0066CC;color:white;"
        f"border-radius:20px;padding:0.1rem 0.55rem;'>{n}</span></h3>",
        unsafe_allow_html=True,
    )
    for i, t in enumerate(output.trade_offs, start=1):
        st.markdown(_tradeoff_card_html(i, t), unsafe_allow_html=True)

    # Risk summary
    st.markdown("""
<div style="
    background:#FFF7ED;
    border:1px solid #FED7AA;
    border-left:4px solid #F97316;
    border-radius:0 10px 10px 0;
    padding:1rem 1.25rem;
    margin-top:0.5rem;
">
    <div style="font-size:0.7rem;font-weight:700;color:#EA580C;
                text-transform:uppercase;letter-spacing:0.08em;
                margin-bottom:0.4rem;">Risk Summary</div>
""" + f'<div style="font-size:0.9rem;color:#431407;line-height:1.65;">{output.risk_summary}</div>'
    + "</div>", unsafe_allow_html=True)


# ── Analysis tab renderer ─────────────────────────────────────────────────────

def _render_analysis_tab() -> None:
    import os as _os
    import mlflow as _mlflow
    import pandas as _pd

    tracking_uri = _os.getenv(
        "MLFLOW_TRACKING_URI",
        "sqlite:///C:/Users/allti/AppData/Local/pub_copilot/mlruns.db",
    )
    _mlflow.set_tracking_uri(tracking_uri)

    ta_col = "metrics.tradeoff_accuracy_score"
    cr_col = "metrics.context_relevance_score"
    mt_col = "metrics.model_tradeoff_score"
    mr_col = "metrics.model_relevance_score"
    hd_col = "metrics.human_model_delta"

    @st.cache_data(ttl=30)
    def _load_runs_df() -> _pd.DataFrame:
        try:
            return _mlflow.search_runs(
                experiment_names=["pub_research_alignment"],
                output_format="pandas",
                max_results=500,
            )
        except Exception:
            return _pd.DataFrame()

    df = _load_runs_df()

    # ── LLM Judge banner — always at top ──────────────────────────────────────
    if not df.empty:
        has_model = mt_col in df.columns and df[mt_col].notna().any()
        unscored = int(df[mt_col].isna().sum()) if mt_col in df.columns else len(df)

        if unscored > 0:
            jc1, jc2 = st.columns([4, 1])
            with jc1:
                st.warning(
                    f"**{unscored} of {len(df)} runs** not yet scored by the LLM judge. "
                    "Click Run to score them now (~1–2 min)."
                )
            with jc2:
                if st.button("▶ Run LLM Judge", type="primary", key="run_judge_btn", use_container_width=True):
                    from policy_planning_copilot.evaluation.judge import run_batch_judge
                    with st.spinner(f"Scoring {unscored} runs with Claude…"):
                        try:
                            results = run_batch_judge()
                            scored = sum(1 for r in results if not r.get("skipped") and "error" not in r)
                            _load_runs_df.clear()
                            st.success(f"Done — {scored} runs scored.")
                            st.rerun()
                        except Exception as exc:
                            st.error(f"Judge run failed: {exc}")
        else:
            st.success(f"All {len(df)} runs scored by LLM judge.")
            has_model = True
    else:
        has_model = False

    if df.empty:
        st.info("No evaluation runs found. Complete some evaluations in the Research tab first.")
        return

    # ── Build comparison DataFrame (MLflow + questions.json) ──────────────────
    q_meta = {q["question_id"]: q for q in load_questions()}

    _empty_float = _pd.Series([None] * len(df), dtype="Float64")

    def _col(name: str) -> _pd.Series:
        return df[name] if name in df.columns else _empty_float.copy()

    display_df = _pd.DataFrame({
        "Q-ID":     _col("params.question_id"),
        "Pillar":   _col("params.primary_pillar").str.replace("_", " ", regex=False),
        "Track":    _col("params.research_track").str.title(),
        "Human TA": _col(ta_col).astype("Float64"),
        "Human CR": _col(cr_col).astype("Float64"),
        "LLM TA":   (_col(mt_col) * 4 + 1).round(1).astype("Float64"),
        "LLM CR":   (_col(mr_col) * 4 + 1).round(1).astype("Float64"),
        "Delta":    _col(hd_col).astype("Float64"),
    })

    if q_meta and "Q-ID" in display_df.columns:
        display_df["Question"] = display_df["Q-ID"].map(
            lambda qid: (q_meta[qid]["question_text"][:90] + "…")
            if qid in q_meta and q_meta[qid].get("question_text") else ""
        )
        display_df["Difficulty"] = display_df["Q-ID"].map(
            lambda qid: q_meta.get(qid, {}).get("difficulty", "").title()
        )
    else:
        display_df["Question"] = ""
        display_df["Difficulty"] = ""

    col_order = ["Q-ID", "Question", "Pillar", "Track", "Difficulty",
                 "Human TA", "Human CR", "LLM TA", "LLM CR", "Delta"]
    display_df = display_df[[c for c in col_order if c in display_df.columns]]

    # ── Summary metrics row ────────────────────────────────────────────────────
    total = len(display_df)
    mean_h_ta  = display_df["Human TA"].mean()  if "Human TA" in display_df.columns else None
    mean_l_ta  = display_df["LLM TA"].mean()    if has_model and "LLM TA" in display_df.columns else None
    delta_vals = display_df["Delta"].dropna()   if "Delta" in display_df.columns else _pd.Series(dtype=float)
    mean_delta = float(delta_vals.mean())   if len(delta_vals) > 0 else None
    agree_rate = float((delta_vals < 0.25).mean()) if len(delta_vals) > 0 else None

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Questions", total)
    m2.metric("Avg Human TA", f"{float(mean_h_ta):.1f}/5" if mean_h_ta is not None and _pd.notna(mean_h_ta) else "—")
    m3.metric("Avg LLM TA",   f"{float(mean_l_ta):.1f}/5" if mean_l_ta  is not None and _pd.notna(mean_l_ta)  else "—")
    m4.metric("Agreement", f"{agree_rate:.0%}" if agree_rate is not None else "—",
              help="% of runs where human & LLM differ by <1 point (normalised 0–1 scale)")
    m5.metric("Mean Delta",   f"{mean_delta:.3f}" if mean_delta is not None else "—")

    st.markdown("<div style='margin-top:1.5rem;'></div>", unsafe_allow_html=True)

    # ── Charts: by pillar and by track ────────────────────────────────────────
    if "params.primary_pillar" in df.columns and ta_col in df.columns:
        cl, cr = st.columns(2)

        with cl:
            st.markdown("**Trade-off Accuracy by Pillar**")
            if has_model and mt_col in df.columns:
                pillar_chart = _pd.DataFrame({
                    "Human (1–5)": df.groupby("params.primary_pillar")[ta_col].mean(),
                    "LLM (1–5)":   df.groupby("params.primary_pillar")[mt_col].mean() * 4 + 1,
                }).rename(index=lambda x: x.replace("_", " ")).sort_values("Human (1–5)", ascending=True)
            else:
                pillar_chart = df.groupby("params.primary_pillar")[ta_col].mean().sort_values(ascending=True).rename(index=lambda x: x.replace("_", " ")).rename("Human (1–5)").to_frame()
            pillar_chart = pillar_chart.reset_index().rename(columns={"params.primary_pillar": "Pillar"})
            pillar_long = pillar_chart.melt(id_vars="Pillar", var_name="Source", value_name="Score")
            pillar_altair = (
                _alt.Chart(pillar_long)
                .mark_bar()
                .encode(
                    x=_alt.X("Pillar:N", axis=_alt.Axis(labelAngle=-30, title="Pillar")),
                    y=_alt.Y("Score:Q", scale=_alt.Scale(domain=[1, 5]), axis=_alt.Axis(title="Avg Score (1–5 scale)")),
                    color=_alt.Color("Source:N", legend=_alt.Legend(title="Source")),
                    xOffset="Source:N",
                )
                .properties(height=320)
            )
            st.altair_chart(pillar_altair, use_container_width=True)

        with cr:
            st.markdown("**Scores by Research Track**")
            if "params.research_track" in df.columns:
                if has_model and mt_col in df.columns:
                    h = df.groupby("params.research_track")[[ta_col, cr_col]].mean()
                    h.columns = ["Human TA", "Human CR"]
                    l = df.groupby("params.research_track")[[mt_col, mr_col]].mean() * 4 + 1
                    l.columns = ["LLM TA", "LLM CR"]
                    track_chart = _pd.concat([h, l], axis=1)
                else:
                    track_chart = df.groupby("params.research_track")[[ta_col, cr_col]].mean()
                    track_chart.columns = ["Human TA", "Human CR"]
                track_chart.index = track_chart.index.str.title()
                track_chart = track_chart.reset_index().rename(columns={"params.research_track": "Track"})
                track_long = track_chart.melt(id_vars="Track", var_name="Metric", value_name="Score")
                track_altair = (
                    _alt.Chart(track_long)
                    .mark_bar()
                    .encode(
                        x=_alt.X("Track:N", axis=_alt.Axis(title="Research Track")),
                        y=_alt.Y("Score:Q", scale=_alt.Scale(domain=[1, 5]), axis=_alt.Axis(title="Avg Score (1–5 scale)")),
                        color=_alt.Color("Metric:N", legend=_alt.Legend(title="Metric")),
                        xOffset="Metric:N",
                    )
                    .properties(height=320)
                )
                st.altair_chart(track_altair, use_container_width=True)

    st.markdown("<div style='margin-top:1.5rem;'></div>", unsafe_allow_html=True)

    # ── Per-question comparison table ──────────────────────────────────────────
    st.markdown(
        "<h3 style='color:#0A1628;font-size:1.05rem;margin-bottom:0.75rem;'>"
        "Per-Question Comparison — Human vs LLM</h3>",
        unsafe_allow_html=True,
    )

    all_pillars = sorted(display_df["Pillar"].dropna().unique().tolist())
    f1, f2, f3, f4 = st.columns([2, 2, 2, 1])
    with f1:
        pillar_filter = st.selectbox("Pillar", ["All pillars"] + all_pillars, key="ana_pillar")
    with f2:
        diff_vals = sorted(display_df["Difficulty"].dropna().unique().tolist())
        diff_filter = st.multiselect("Difficulty", diff_vals, default=diff_vals, key="ana_diff")
    with f3:
        sort_opt = st.selectbox(
            "Sort by",
            ["Delta ↓ (biggest disagreements first)", "Q-ID ↑", "Human TA ↑ (worst first)"],
            key="ana_sort",
        )
    with f4:
        disagree_only = st.toggle("Disagreements only\n(Δ ≥ 0.25)", key="ana_disagree")

    tbl = display_df.copy()
    if pillar_filter != "All pillars":
        tbl = tbl[tbl["Pillar"] == pillar_filter]
    if diff_filter:
        tbl = tbl[tbl["Difficulty"].isin(diff_filter)]
    if disagree_only and "Delta" in tbl.columns:
        tbl = tbl[tbl["Delta"].fillna(0) >= 0.25]

    sort_map = {
        "Delta ↓ (biggest disagreements first)": ("Delta", False),
        "Q-ID ↑": ("Q-ID", True),
        "Human TA ↑ (worst first)": ("Human TA", True),
    }
    sort_col, sort_asc = sort_map[sort_opt]
    if sort_col in tbl.columns:
        tbl = tbl.sort_values(sort_col, ascending=sort_asc, na_position="last")

    st.caption(f"Showing {len(tbl)} of {total} questions")

    col_cfg = {
        "Q-ID":       st.column_config.TextColumn("Q-ID", width=70),
        "Question":   st.column_config.TextColumn("Question", width="large"),
        "Pillar":     st.column_config.TextColumn("Pillar", width=160),
        "Track":      st.column_config.TextColumn("Track", width=70),
        "Difficulty": st.column_config.TextColumn("Difficulty", width=85),
        "Human TA":   st.column_config.NumberColumn("Human TA", format="%.0f", min_value=1, max_value=5, width=95),
        "Human CR":   st.column_config.NumberColumn("Human CR", format="%.0f", min_value=1, max_value=5, width=95),
        "LLM TA":     st.column_config.NumberColumn("LLM TA",   format="%.1f", min_value=1, max_value=5, width=95),
        "LLM CR":     st.column_config.NumberColumn("LLM CR",   format="%.1f", min_value=1, max_value=5, width=95),
        "Delta":      st.column_config.ProgressColumn("Delta", min_value=0, max_value=1, format="%.2f", width=110),
    }

    st.dataframe(
        tbl.reset_index(drop=True),
        column_config=col_cfg,
        use_container_width=True,
        height=520,
        hide_index=True,
    )


# ── Sidebar ────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("""
<div style="padding:0.5rem 0 0.25rem;">
    <div style="font-size:1.4rem;font-weight:700;color:#FFFFFF;">💧 Policy Planning Copilot</div>
    <div style="font-size:0.75rem;color:#64B5F6;margin-top:0.2rem;">
        Trade-off engine · Singapore National Water Agency
    </div>
</div>
""", unsafe_allow_html=True)

    st.divider()

    # ── Question bank ──────────────────────────────────────────────────────
    st.markdown("<div style='font-size:0.7rem;font-weight:700;color:#64B5F6;"
                "text-transform:uppercase;letter-spacing:0.1em;margin-bottom:0.4rem;'>"
                "Question Bank</div>", unsafe_allow_html=True)

    questions = load_questions()

    if questions:
        category_filter = st.selectbox(
            "Filter by category:",
            options=_ALL_CATEGORIES,
            key="category_filter",
            label_visibility="collapsed",
        )

        # Reset index when category changes
        if category_filter != st.session_state.prev_category:
            st.session_state.q_index = 0
            st.session_state.prev_category = category_filter

        filtered = (
            questions if category_filter == "All categories"
            else [q for q in questions if q.get("primary_category") == category_filter]
        )

        q_index = max(0, min(st.session_state.q_index, len(filtered) - 1))
        st.session_state.q_index = q_index
        selected_question = filtered[q_index]

        # Question card
        st.markdown(
            _question_card_html(selected_question, q_index, len(filtered)),
            unsafe_allow_html=True,
        )

        # Navigation buttons
        col_prev, col_counter, col_next = st.columns([1, 1.5, 1])
        with col_prev:
            if st.button("← Prev", disabled=(q_index == 0), use_container_width=True):
                st.session_state.q_index -= 1
                st.session_state["auto_run"] = True
                st.rerun()
        with col_counter:
            st.markdown(
                f"<div style='text-align:center;font-size:0.75rem;color:#64B5F6;"
                f"padding:0.4rem 0;'>{q_index + 1} / {len(filtered)}</div>",
                unsafe_allow_html=True,
            )
        with col_next:
            if st.button("Next →", disabled=(q_index >= len(filtered) - 1), use_container_width=True):
                st.session_state.q_index += 1
                st.session_state["auto_run"] = True
                st.rerun()

        query_text = selected_question["question_text"]

    else:
        st.warning("questions.json not found. Run the generator first.")
        query_text = st.text_area("Enter a custom query:", height=80)
        selected_question = {"question_id": "custom", "question_text": query_text,
                             "primary_category": "", "difficulty": "", "clashing_pillars": []}

    st.divider()

    # ── Domain context ─────────────────────────────────────────────────────
    st.markdown("<div style='font-size:0.7rem;font-weight:700;color:#64B5F6;"
                "text-transform:uppercase;letter-spacing:0.1em;margin-bottom:0.4rem;'>"
                "Your Professional Context</div>", unsafe_allow_html=True)

    evaluator_context = st.text_area(
        label="context",
        placeholder=(
            "e.g. Senior coastal engineer reviewing sea-level resilience "
            "budgets for the 2050 masterplan..."
        ),
        height=90,
        key="evaluator_context",
        label_visibility="collapsed",
    )
    if evaluator_context and evaluator_context.strip():
        st.success("✓ Context set")
    else:
        st.caption("Your context shapes how you score trade-off accuracy. "
                   "The AI does not read this — it informs your own evaluation. "
                   "Press **Tab** to accept the suggestion.")

    # Tab-to-accept: fills the textarea with the placeholder suggestion when empty
    components.html("""
<script>
(function () {
    const SUGGESTION = "Senior coastal engineer reviewing sea-level resilience budgets for the 2050 masterplan";
    const PLACEHOLDER_SNIPPET = "Senior coastal engineer";

    function attach() {
        const textareas = window.parent.document.querySelectorAll("textarea");
        for (const ta of textareas) {
            if (ta.placeholder && ta.placeholder.includes(PLACEHOLDER_SNIPPET) && !ta._tabAttached) {
                ta._tabAttached = true;
                ta.addEventListener("keydown", function (e) {
                    if (e.key === "Tab" && !ta.value.trim()) {
                        e.preventDefault();
                        // Trigger React's synthetic onChange via the native value setter
                        const setter = Object.getOwnPropertyDescriptor(
                            window.parent.HTMLTextAreaElement.prototype, "value"
                        ).set;
                        setter.call(ta, SUGGESTION);
                        ta.dispatchEvent(new Event("input", { bubbles: true }));
                    }
                });
            }
        }
    }

    // Retry until the textarea is mounted (Streamlit renders async)
    const ticker = setInterval(function () {
        attach();
        const done = Array.from(window.parent.document.querySelectorAll("textarea"))
            .some(function (ta) { return ta._tabAttached; });
        if (done) clearInterval(ticker);
    }, 200);

    // Stop retrying after 15 s regardless
    setTimeout(function () { clearInterval(ticker); }, 15000);
})();
</script>
""", height=0)

    st.divider()

    # ── Research track ─────────────────────────────────────────────────────
    st.markdown("<div style='font-size:0.7rem;font-weight:700;color:#64B5F6;"
                "text-transform:uppercase;letter-spacing:0.1em;margin-bottom:0.4rem;'>"
                "Research Track</div>", unsafe_allow_html=True)

    track_option = st.radio(
        label="track",
        options=list(_TRACK_INFO.keys()),
        index=0,
        key="track_radio",
        label_visibility="collapsed",
    )
    icon_title, desc, track_override = _TRACK_INFO[track_option]
    st.markdown(
        f"<div style='background:#1E3A5F;border:1px solid #2D5A8E;border-radius:8px;"
        f"padding:0.75rem 1rem;margin-top:0.4rem;font-size:0.8rem;'>"
        f"<div style='font-weight:600;color:#64B5F6;margin-bottom:0.3rem;'>{icon_title}</div>"
        f"<div style='color:#A8D4F0;line-height:1.55;'>{desc}</div></div>",
        unsafe_allow_html=True,
    )


# ── Main area ──────────────────────────────────────────────────────────────────

# Header banner (always visible, above tabs)
st.markdown("""
<div style="
    background: linear-gradient(135deg, #0A1628 0%, #0066CC 100%);
    padding: 1.75rem 2rem;
    border-radius: 12px;
    margin-bottom: 1.5rem;
    box-shadow: 0 4px 15px rgba(0,102,204,0.2);
">
    <h1 style="color:white;margin:0;font-size:1.6rem;font-weight:700;">
        💧 Policy Planning Copilot
    </h1>
    <p style="color:#A8D4F0;margin:0.4rem 0 0;font-size:0.875rem;">
        Surfaces zero-sum trade-offs in water engineering and policy decisions
        &nbsp;·&nbsp; Singapore National Water Agency
    </p>
</div>
""", unsafe_allow_html=True)

research_tab, analysis_tab = st.tabs(["🔍 Research", "📊 Analysis"])

with research_tab:
    if not query_text:
        st.info("Select a question from the sidebar or enter a custom query to begin.")
    else:
        # Active query card
        st.markdown(_active_query_html(selected_question), unsafe_allow_html=True)

        # Inject question_id to bust Streamlit's iframe cache — static HTML is never re-executed
        _qid_js = json.dumps(selected_question.get("question_id", ""))
        components.html(f"""
<script>
(function() {{
    var _qid = {_qid_js};
    var old = window.parent.document.getElementById('_pub_sticky_banner');
    if (old) old.remove();

    var banner = window.parent.document.createElement('div');
    banner.id = '_pub_sticky_banner';

    var sidebar = window.parent.document.querySelector('[data-testid="stSidebar"]');
    var sidebarW = sidebar ? sidebar.getBoundingClientRect().width : 0;

    banner.style.cssText = [
        'position:fixed', 'top:3.75rem', 'left:' + sidebarW + 'px', 'right:0',
        'z-index:9000', 'display:none',
        'background:#EFF6FF', 'border-bottom:2px solid #0066CC',
        'padding:0.55rem 2rem',
        'font-family:sans-serif', 'font-size:0.875rem', 'color:#1A2332',
        'box-shadow:0 2px 8px rgba(0,102,204,0.18)',
        'white-space:normal', 'word-break:break-word'
    ].join(';');

    window.parent.document.body.appendChild(banner);

    function attach() {{
        var card = window.parent.document.getElementById('active-query-card');
        if (!card) {{ setTimeout(attach, 150); return; }}
        banner.innerHTML =
            '<span style="font-size:0.62rem;font-weight:700;color:#0066CC;' +
            'text-transform:uppercase;letter-spacing:0.08em;margin-right:0.75rem;">' +
            'Research Query</span>' + (card.dataset.queryText || card.innerText || '');
        new window.parent.IntersectionObserver(
            function(entries) {{
                banner.style.display = entries[0].isIntersecting ? 'none' : 'block';
            }},
            {{ threshold: 0 }}
        ).observe(card);
    }}
    attach();
}})();
</script>
""", height=0)

        run_button = st.button("Run Research", type="primary", use_container_width=True)

        _last_q = st.session_state.get("last_question")
        _results_match = (
            not _last_q
            or _last_q.get("question_id") == selected_question.get("question_id")
        )
        auto_run = st.session_state.pop("auto_run", False)
        if run_button or auto_run or ("last_result" in st.session_state and _results_match):
            if run_button or auto_run:
                with st.spinner("Running research… this may take a few seconds"):
                    try:
                        state = _run_research(query_text, track_override)
                        st.session_state["last_result"] = state
                        st.session_state["last_question"] = selected_question
                        if _out := state.get("validated_output"):
                            SESSION_CACHE_PATH.write_text(
                                json.dumps(
                                    {"output": _out.model_dump(mode="json"), "question": selected_question},
                                    ensure_ascii=False, indent=2,
                                ),
                                encoding="utf-8",
                            )
                    except Exception as exc:
                        st.error(f"Research failed: {exc}")

            state = st.session_state.get("last_result", {})
            current_question = st.session_state.get("last_question", selected_question)
            output: ResearchOutput | None = state.get("validated_output")

            if output is None:
                st.error("Research did not produce a valid output after retries.")
                errors = state.get("validation_errors", [])
                if errors:
                    with st.expander("Validation errors"):
                        for e in errors:
                            st.code(e)
            else:
                st.divider()
                _render_research_output(output)

                # ── Evaluation panel ───────────────────────────────────────────────
                st.markdown("<div style='margin-top:1.5rem;'></div>", unsafe_allow_html=True)

                def _safe_score(key: str, default: int = 3) -> int:
                    try:
                        return max(1, min(5, int(st.query_params.get(key) or default)))
                    except (TypeError, ValueError):
                        return default

                _ts = _safe_score("eval_ts")
                _rs = _safe_score("eval_rs")

                def _ck(val: int, target: int) -> str:
                    return "checked" if val == target else ""

                def _radio_cells(name: str, current: int) -> str:
                    return "".join(
                        f'<td style="text-align:center;padding:0.55rem 0;vertical-align:middle;">'
                        f'<input type="radio" name="{name}" value="{v}" {_ck(current, v)} '
                        f'style="width:1.1rem;height:1.1rem;cursor:pointer;accent-color:#0066CC;margin:0;"></td>'
                        for v in range(1, 6)
                    )

                with st.container(border=True):
                    st.markdown(
                        "<div style='font-size:1rem;font-weight:700;color:#0A1628;margin-bottom:0.2rem;'>"
                        "Rate this research output <span style='color:#E53E3E;'>*</span></div>"
                        "<div style='font-size:0.82rem;color:#64748B;margin-bottom:0.9rem;'>"
                        "1 = Very poor &nbsp;&nbsp;&nbsp;&nbsp;&nbsp; 5 = Excellent</div>",
                        unsafe_allow_html=True,
                    )

                    st.markdown(f"""
<table id="pub-eval-matrix" style="width:100%;border-collapse:collapse;
    font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;">
  <thead>
    <tr>
      <td style="width:42%;"></td>
      <th style="text-align:center;font-weight:700;font-size:0.95rem;color:#374151;padding-bottom:0.5rem;">1</th>
      <th style="text-align:center;font-weight:700;font-size:0.95rem;color:#374151;padding-bottom:0.5rem;">2</th>
      <th style="text-align:center;font-weight:700;font-size:0.95rem;color:#374151;padding-bottom:0.5rem;">3</th>
      <th style="text-align:center;font-weight:700;font-size:0.95rem;color:#374151;padding-bottom:0.5rem;">4</th>
      <th style="text-align:center;font-weight:700;font-size:0.95rem;color:#374151;padding-bottom:0.5rem;">5</th>
    </tr>
  </thead>
  <tbody>
    <tr style="border-top:1px solid #E5E7EB;">
      <td style="font-size:0.875rem;font-weight:500;color:#1A2332;
                 padding:0.8rem 1rem 0.8rem 0;vertical-align:middle;">
        Trade-off accuracy<br>
        <span style="font-size:0.72rem;color:#64748B;font-weight:400;">
          Did AI capture the correct pillars in conflict?</span>
      </td>
      {_radio_cells("eval_ts", _ts)}
    </tr>
    <tr style="border-top:1px solid #E5E7EB;">
      <td style="font-size:0.875rem;font-weight:500;color:#1A2332;
                 padding:0.8rem 1rem 0.8rem 0;vertical-align:middle;">
        Context relevance<br>
        <span style="font-size:0.72rem;color:#64748B;font-weight:400;">
          Are trade-offs the right ones for this question?</span>
      </td>
      {_radio_cells("eval_rs", _rs)}
    </tr>
  </tbody>
</table>
""", unsafe_allow_html=True)

                    # Sync HTML radio → URL query params silently (no Streamlit rerun).
                    # On submit click, Streamlit reruns and reads the updated params.
                    components.html("""
<script>
(function () {
    function syncToUrl(name, val) {
        var p = new URLSearchParams(window.parent.location.search);
        p.set(name, val);
        window.parent.history.replaceState(null, '', '?' + p.toString());
    }
    function attach() {
        var radios = window.parent.document.querySelectorAll(
            '#pub-eval-matrix input[type=radio]'
        );
        if (!radios.length) { setTimeout(attach, 150); return; }
        radios.forEach(function (r) {
            if (!r._pubSynced) {
                r._pubSynced = true;
                r.addEventListener('change', function () {
                    syncToUrl(this.name, this.value);
                });
            }
        });
    }
    attach();
})();
</script>
""", height=0)

                    st.markdown(
                        "<p style='font-size:0.82rem;color:#64748B;margin:0.1rem 0 0.75rem;line-height:1.5;'>"
                        "Score based on your professional context. "
                        "Logged to MLflow to train the autonomous research critic.</p>",
                        unsafe_allow_html=True,
                    )

                    st.markdown(
                        "<p style='font-size:0.875rem;font-weight:500;color:#1A2332;"
                        "margin:0 0 0.3rem;'>Notes <span style='color:#94A3B8;font-weight:400;"
                        "font-size:0.8rem;'>(optional) — what was missed, what context matters most?</span></p>",
                        unsafe_allow_html=True,
                    )
                    evaluator_notes = st.text_area(
                        "eval_notes_label",
                        height=80,
                        key="eval_notes",
                        label_visibility="hidden",
                    )

                    submit = st.button(
                        "✓ Submit Evaluation to MLflow",
                        type="primary",
                        use_container_width=True,
                        key="eval_submit",
                    )

                if submit:
                    payload = EvaluationPayload(
                        run_id=str(uuid.uuid4()),
                        question_id=current_question.get("question_id", "custom"),
                        question_text=current_question.get("question_text", query_text),
                        research_track=output.research_track,
                        primary_pillar=output.primary_pillar.value,
                        trade_off_count=len(output.trade_offs),
                        cited_claim=output.cited_claim,
                        source_url=output.source_url,
                        risk_summary=output.risk_summary,
                        tradeoff_accuracy_score=_ts,
                        context_relevance_score=_rs,
                        evaluator_notes=evaluator_notes or None,
                        evaluated_at=datetime.now(timezone.utc),
                    )

                    with st.spinner("Logging to MLflow…"):
                        try:
                            mlflow_run_id = log_research_evaluation(payload, output)
                            st.success(f"Logged successfully — MLflow run ID: `{mlflow_run_id}`")
                            st.caption("Run `mlflow ui` in the terminal to view all evaluations.")
                        except Exception as exc:
                            st.error(f"MLflow logging failed: {exc}")

with analysis_tab:
    _render_analysis_tab()
