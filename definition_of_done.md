# Definition of Done

## Phase 1 — Foundations

- [ ] All directories exist; all `__init__.py` files resolve without ImportError
- [ ] `pytest tests/test_schemas.py` passes with 0 failures
- [ ] `ResearchOutput` with empty `trade_offs` raises `ValidationError`
- [ ] `ResearchOutput` with solution language in `cited_claim` raises `ValidationError`
- [ ] `ResearchOutput` with `sacrificed_pillar == primary_pillar` raises `ValidationError`
- [ ] `python -m policy_planning_copilot.question_gen.generator` completes without error
- [ ] `questions.json` contains exactly 100 entries
- [ ] All 15 required categories are represented in `questions.json`
- [ ] Every question has `clashing_pillars` with ≥1 entry distinct from `primary_pillar`

## Phase 2 — Research Tracks + LangGraph

- [ ] `pytest tests/test_graph.py` passes with 0 failures
- [ ] Fast track: `exa_search` → `exa_similar` → `fast_synthesize` → `validate_output` → END completes end-to-end with mocked clients
- [ ] Deep track: `firecrawl_seed` → `extract_highlights` → `deep_synthesize` → `validate_output` → END completes end-to-end with mocked clients
- [ ] If synthesizer returns `trade_offs: []`, the graph retries (up to `max_retries`) and populates `validation_errors`
- [ ] After `max_retries` exhausted, graph exits to END with `validated_output: None` and non-empty `validation_errors`
- [ ] `track_decision` is set correctly by `route_track` node based on query complexity

## Phase 3 — Evaluation Dashboard + MLflow

- [ ] `streamlit run policy_planning_copilot/dashboard/app.py` launches without error
- [ ] Question selector populates from `questions.json`
- [ ] Clicking "Run Research" invokes the compiled graph and renders trade-off cards
- [ ] Submit button calls `log_research_evaluation()` and displays the MLflow run ID
- [ ] `mlflow ui` shows the `pub_research_alignment` experiment with logged params and metrics
- [ ] MLflow run artifact `full_research_output.json` is readable and validates against `ResearchOutput`

## System-Wide Invariants (must hold at all phases)

- The system NEVER outputs a `ResearchOutput` with `trade_offs: []`
- The system NEVER uses prescriptive language ("we should", "the solution is", etc.) in `cited_claim`
- `source_url` always matches `^https?://` — no search engine result pages
- `sacrificed_pillar` in any `TradeOff` always differs from the parent `ResearchOutput.primary_pillar`
