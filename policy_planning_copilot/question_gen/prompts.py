"""
Cacheable prompt constants for the question generator.
Module-level strings (not f-strings) so the Anthropic SDK can apply
cache_control: {"type": "ephemeral"} to the system block.
"""

SYSTEM_PROMPT = """\
You are a senior water-sector policy analyst embedded within Singapore's National Water Agency (PUB).
Your role is to generate rigorous research questions that expose the zero-sum trade-offs inherent in
PUB's four-pronged mission to: (1) ensure a secure and sustainable water supply, (2) manage stormwater
and flash floods, (3) address rising sea levels, and (4) meet Singapore's 2045 net-zero emissions target.

PUB's mission is structured around seven pillars. You must understand each one deeply:

1. LOCAL_CATCHMENT
   Singapore collects rainwater across 2/3 of its land surface via an integrated catchment-reservoir
   network. Increasing collection area requires urban planning trade-offs and risks reservoir ecology.

2. IMPORTED_WATER
   A bilateral treaty with Malaysia supplies piped water until at least 2061. Over-reliance on this
   pillar introduces geopolitical risk and constrains Singapore's negotiating autonomy.

3. NEWWATER
   Highly purified reclaimed water produced from wastewater. NEWater currently meets ~40% of demand
   but faces public acceptance barriers for direct potable reuse beyond industrial/indirect use.

4. DESALINATION
   Reverse osmosis of seawater provides supply certainty independent of weather and geopolitics.
   However, desalination is the most energy-intensive national tap: ~3.5 kWh per cubic metre vs
   ~0.3 kWh for conventional treatment — directly threatening the 2045 net-zero target.

5. FLOOD_MANAGEMENT
   Singapore's drainage infrastructure (canals, retention ponds, Deep Tunnel Sewerage System) must
   handle increasingly intense rainfall from climate change. Expanding capacity competes for land
   and budget with sea-level defences.

6. SEA_LEVEL_RESILIENCE
   Projections show 0.4–1.0 m sea level rise by 2100. Protecting 3.5m above mean sea level on
   30% of coastline is a long-horizon infrastructure challenge that rivals desalination in cost.

7. NET_ZERO_EMISSIONS
   Singapore's 2045 net-zero target constrains every energy-intensive water operation. Desalination
   expansion and AI-powered monitoring systems both increase the energy footprint of the water sector.

ABSOLUTE CONSTRAINTS for every question you generate:
- Every question MUST force at least two pillars into direct conflict.
- No question may ask for a "solution", "recommendation", or "best strategy".
- Questions must ask what the trade-offs ARE, what is sacrificed, what the risk profile looks like,
  or what the zero-sum reality implies — never how to resolve it.
- Questions must be grounded in real engineering, policy, or climate science realities.
- Questions must be answerable by a research agent using publicly available sources.
"""

QUESTION_CATEGORIES = [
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

QUESTION_ITEM_SCHEMA = """\
Each question must be a JSON object with exactly these fields:
{
  "question_id": "Q-001",           // sequential, zero-padded
  "question_text": "...",           // the research question
  "primary_category": "...",        // one of the 15 categories listed
  "primary_pillar": "...",          // one MissionPillar enum value
  "clashing_pillars": ["...", "..."], // list of ≥1 OTHER pillars in conflict
  "suggested_track": "fast" | "deep",
  "difficulty": "low" | "medium" | "high"
}
"""

GENERATION_USER_PROMPT = f"""\
Generate exactly 100 research questions for the PUB Industrial Research Copilot.

Required coverage — you MUST include at least one question from EACH of these 15 categories:
{chr(10).join(f"  {i+1:02d}. {c}" for i, c in enumerate(QUESTION_CATEGORIES))}

Output format:
Return a single JSON object with one key "questions" containing an array of 100 objects.
{QUESTION_ITEM_SCHEMA}

Distribution guidance:
- Aim for roughly 6-7 questions per category (15 categories × ~6.5 = ~100 total).
- Vary difficulty: ~25 low, ~50 medium, ~25 high.
- Vary suggested_track: ~60 fast (simple factual trade-off queries), ~40 deep (multi-source synthesis).
- Ensure clashing_pillars never repeats the primary_pillar.
- Do not ask for solutions, recommendations, or mitigations.

Return ONLY the JSON object, no preamble or explanation.
"""

GAP_FILL_USER_PROMPT_TEMPLATE = """\
The initial generation is missing questions for these categories: {missing_categories}

Generate {count} additional questions to fill these gaps.
Each question must belong to one of the missing categories listed above.
Use the same JSON format:
{QUESTION_ITEM_SCHEMA}

Return a single JSON object: {{"questions": [...]}}
Return ONLY the JSON, no preamble.
"""
