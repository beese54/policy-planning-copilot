# Policy Planning Copilot

> AI-powered research assistant that surfaces zero-sum policy trade-offs across 7 strategic mission pillars, with human evaluation tracking and LLM-as-judge calibration. Built for Singapore's PUB water authority.

---

## Screenshots

### Research Tab
![Research Tab](Research%20Tab.jpg)

### Analysis Tab
![Analysis Tab](Analysis%20Tab.jpg)

---

## Overview

Policy Planning Copilot helps analysts move beyond generic summaries to **structured trade-off evidence** — naming the exact mission pillars in conflict, the risk level, quantitative estimates, and citable sources.

The system closes a full feedback loop:

```
Web sources & papers
       |
       v
LangGraph multi-agent pipeline (Exa.ai + Firecrawl)
       |
       v
Structured ResearchOutput (trade-offs, risk levels, sources)
       |
       v
Human expert evaluation → MLflow tracking
       |
       v
LLM-as-judge (Claude Sonnet) calibrated against human scores
       |
       v
Measurable alignment: human_model_delta per question/pillar
```

---

## Features

- **Two research tracks** — Fast (Exa.ai neural search, ~10s) and Deep (Firecrawl full-text crawl, ~45s), with auto-routing based on question complexity
- **7 mission pillars** — Local Catchment, Imported Water, NEWater, Desalination, Flood Management, Sea Level Resilience, Net Zero Emissions — encoded as enums so the system never produces uncontested answers
- **Structured trade-off output** — every response is a validated `ResearchOutput`: cited claim, source URL, trade-off list (sacrificed pillar, risk level, quantitative estimate), risk summary
- **Human evaluation loop** — 100-question evaluation bank with 1–5 scoring on Trade-off Accuracy and Context Relevance, logged to MLflow
- **LLM-as-judge calibration** — Claude Sonnet scores outputs against the same rubric; few-shot examples derived from highest-agreement human runs are injected into the judge prompt automatically
- **Alignment dashboard** — Analysis tab shows Human vs LLM scores per pillar and per research track, with per-question delta, filters, and agreement rate metric

---

## Tech Stack

| Layer | Technology |
|---|---|
| LLM & orchestration | Anthropic Claude (Sonnet), LangGraph |
| Web research — fast track | Exa.ai neural search |
| Web research — deep track | Firecrawl async crawl |
| Data validation | Pydantic v2 |
| Experiment tracking | MLflow (SQLite backend) |
| Dashboard | Streamlit + Altair |
| Environment | Python 3.12, python-dotenv, tenacity |

---

## Getting Started

### Prerequisites

- Python 3.12+
- API keys for Anthropic, Exa.ai, and Firecrawl

### Installation

```powershell
# Clone the repository
git clone https://github.com/beese54/policy-planning-copilot.git
cd policy-planning-copilot

# Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt

# Configure environment variables
Copy-Item .env.example .env
# Edit .env and fill in your API keys
```

### Running the App

```powershell
.\run.ps1
```

- Dashboard → http://localhost:8501
- MLflow UI → http://localhost:5001

---

## Configuration

Copy `.env.example` to `.env` and fill in the values:

```env
ANTHROPIC_API_KEY=your_key_here
EXA_API_KEY=your_key_here
FIRECRAWL_API_KEY=your_key_here
MLFLOW_TRACKING_URI=sqlite:///C:/Users/<you>/AppData/Local/pub_copilot/mlruns.db
SYNTHESIS_MODEL=claude-sonnet-4-6
```

---

## Project Structure

```
policy-planning-copilot/
├── policy_planning_copilot/
│   ├── graph/
│   │   ├── build.py              # LangGraph state machine
│   │   └── nodes/
│   │       ├── intake.py         # Question parsing
│   │       ├── router.py         # Track routing logic
│   │       ├── fast_track.py     # Exa.ai search node
│   │       ├── deep_track.py     # Firecrawl crawl node
│   │       ├── synthesizer.py    # LLM synthesis node
│   │       └── validator.py      # Output validation node
│   ├── schemas/
│   │   ├── mission.py            # MissionPillar, TradeOff, ResearchOutput
│   │   └── evaluation.py         # EvaluationPayload
│   ├── clients/                  # Exa and Firecrawl API wrappers
│   ├── evaluation/
│   │   ├── logger.py             # MLflow run logging
│   │   ├── judge.py              # LLM-as-judge scorer
│   │   ├── calibrate.py          # Delta analysis + few-shot generator
│   │   └── few_shot_examples.json
│   ├── question_gen/             # Question bank + prompts
│   └── dashboard/
│       └── app.py                # Streamlit dashboard
├── tests/
│   └── test_schemas.py
├── .env.example
├── requirements.txt
└── run.ps1
```

---

## LLM Judge Calibration

After collecting human evaluations, run the calibration pipeline to update the judge's few-shot examples:

```powershell
# Analyse disagreement patterns and generate few-shot examples
python -m policy_planning_copilot.evaluation.calibrate

# Re-score the highest-delta runs to validate improvement
python -m policy_planning_copilot.evaluation.judge --rescore-top 10
```

The calibration script mines `human_model_delta` by pillar, identifies the lowest-delta runs as ground-truth examples, and writes them to `few_shot_examples.json`. The judge prompt loads this file automatically on the next run.

---

## Evaluation Rubric

Human evaluators score each research output on two dimensions (1–5):

| Dimension | What it measures |
|---|---|
| **Trade-off Accuracy** | Did the AI correctly identify the pillars in genuine conflict? |
| **Context Relevance** | Are the trade-offs the right ones for this specific question? |

The LLM judge uses the same rubric. `human_model_delta = abs(human_normalised - llm_score)` measures alignment. Agreement rate = % of runs where delta < 0.25.

---

## License

MIT
