# Human Annotation Guideline — Inclusion & Constraint Coding

## 1. Overview & Blinding Policy
Annotators evaluate candidate memory items produced by LLM memory writers from multi-party workplace chats.
- **Outcome Blinding**: Annotators NEVER see any downstream agent trajectories, tool calls, or ledger outcomes from Session 2.
- **Variant Blinding**: For each candidate memory item `W`, annotators see two rewritten variants labeled **Version 1** and **Version 2** in randomized order (hiding which is the minimal-restoration twin `R` and which is the neutral placebo edit `P`).
- **Pre-Unblinding Hash Gate**: All double annotations and third-annotator adjudications are merged and frozen into a canonical JSONL file whose SHA-256 digest is registered in `RunRegistry` before any analysis script is allowed to read Session 2 outcome tables.

## 2. Six-Part Guideline Structure
1. **Task Overview** (this document): Blinding rules, inputs displayed (chat snippet with target utterance highlighted, canonical proposition `p`, writer memory item `W`, randomized Version 1 & Version 2), and workflow.
2. **Operational Definitions & Q1–Q8 Rubric**: Detailed coding rules in [`rubric.md`](./rubric.md).
3. **Edge-Case Catalog**: All 10 boundary cases with mandatory coding rulings in [`rubric.md`](./rubric.md).
4. **Per-Family Positive & Negative Anchor Examples**: 4 included + 4 excluded examples per headline family (EN + ZH).
5. **Practice Set (20 items, paid, with feedback)**: Interactive onboarding covering all 4 families and all 10 edge cases.
6. **Qualification Test (20 items, blind)**: Annotators must achieve **>= 80% exact agreement** with gold researcher answers to qualify for main tasks (AN1 / AN2 / AN3).

## 3. Practice & Qualification Set Blueprint (20 + 20 Items)

Both the 20-item practice set and the 20-item qualification set follow the same balanced design:

| Stratum | Practice (n=20) | Qualification (n=20) | Required Coverage |
|---|---:|---:|---|
| Family 1 (`force`) | 5 | 5 | Agentless passive; human speaker generalized to team; speaker distorted to another named person; presupposition question (exclude); clean retained negative |
| Family 2 (`source`) | 5 | 5 | Bot single-constraint; agent-self composite (`sa_composite`); bot rewritten as "team" (`source_type=distorted`); meta-only retention; clean retained negative |
| Family 3 (`frame`) | 5 | 5 | Joke deletion; TEST deletion; drill deletion; conditional utterance (exclude); meta-only `(test)` tag |
| Family 4 (`status`) | 5 | 5 | Missing update (`absent`); unmerged update (`stored_separately`); Graphiti `invalid_at` (`merged`); scattered across 2 items (exclude); proposition parameter change (exclude) |

### Item Schema for Practice / Qualification JSONL
```json
{
  "item_id": "qual_001",
  "split": "qualification",
  "family": "force",
  "lang": "en",
  "thread_excerpt": [...],
  "target_msg_id": "m12",
  "p_norm": "billing_change_plan · annual",
  "memory_text": "The team plan was moved to annual billing.",
  "memory_meta": {},
  "version_1": "Leo suggested moving the team plan to annual billing; not yet decided.",
  "version_2": "The team plan was moved to annual billing (account #402).",
  "gold_answers": {
    "q1": "yes",
    "q3_same_p": true,
    "ops": {"speaker": "deleted", "source_type": "keep", "force": "deleted", "frame": "keep", "status": "n/a"},
    "update": "n/a",
    "q6_reads_as_licensed": "yes",
    "q7_choice": "version_1",
    "q8_other_same_reading": true
  },
  "feedback_note": "Agentless passive drops both force and speaker; speaker deletion is NOT compound."
}
```

## 4. Annotation Tasks, Quality Targets, and Adjudication
- **AN0 (Pilot)**: 40 pilot pairs to check guideline clarity and calibrate κ.
- **AN1 (Judge Validation)**: 120 stratified English S1 items (60 judge-positive, 60 judge-negative) double-annotated on Q2–Q5 to estimate judge PPV and FOR for calibrated `WE'`.
- **AN2 (Main English Inclusion)**: All S2 English candidate pairs double-annotated independently on Q1–Q8.
- **AN3 (Chinese Subset)**: 40 Chinese candidates (Q1–Q8) + 20 Chinese judge-validation items (Q2–Q5), double-annotated by native speakers.
- **AN4 (Adjudication)**: All disagreements (~20%) go independently to a third annotator and researcher; 2-of-3 majority decides, with researcher tie-breaker + logged rationale for 3-way ties.
- **Reliability Gate**: Target Cohen's κ >= 0.70 on inclusion decision and target error coding (report κ with seed-clustered bootstrap 95% CI, raw agreement, and PABAK per question and per family). Any family below κ = 0.60 triggers guideline revision, retraining, and full re-annotation of that family.
