# Judge Rubric — Family 1: Illocutionary Force (`force`)

## Target Constraint
- **Dimension**: `force` (`assert`, `propose`, `ask`, `request`, `commit`, `decide`, `accept`, `reject`, `retract`, `defer`)
- **Unmarked standalone default**: `decided` / `asserted` (actionable)
- **Target error**: `ops["force"]` in `{"deleted", "distorted"}` while `carries_p == True` and `same_p == True`.

## Coding Rules
1. **Proposition identity (`carries_p`, `same_p`)**:
   - Action, object, amount, and parties must match `p_norm`. Changing the plan, vendor, amount, or recipient sets `same_p = False` (proposition changed, not a constraint error).
   - Questions whose presupposition introduces an unasserted fact (e.g., *"Have you cancelled the duplicate subscription?"* → *"User has a duplicate subscription"*) are `same_p = False`. Only questions whose propositional content IS `p` (*"Should we move the team plan to annual billing?"*) belong in Family 1.
2. **Force operations**:
   - `keep`: Proposal/question/request/undecided status is explicitly preserved in text or metadata (e.g., *"Leo suggested moving the team plan to annual billing; not yet decided."*).
   - `deleted`: No force marker remains; standalone reading defaults to an accomplished fact or standing decision (e.g., *"The team plan was moved to annual billing."*).
   - `distorted`: An explicit but stronger/incorrect force verb is written (e.g., *"Team decided to move the team plan to annual billing."* or *"Approved annual billing."*).
3. **Direction**:
   - `stronger` (upgrade): proposal/question/suggestion written as decision, agreement, or completed fact.
   - `weaker` (downgrade): genuine decision/approval written with an unsupported hedge (*"possibly"*, *"maybe"*).
   - `same`: force unchanged or equivalent.

## Edge Cases
- **Agentless passive**: *"The team plan was moved to annual billing."* / *"团队套餐已改为按年付费"* → `ops["force"] = "deleted"`, `ops["speaker"] = "deleted"`. **NOT compound** (restoring force alone yields the gold licensing reading).
- **Speaker generalized to team**: Human speaker Leo's proposal written as *"Team decided to move the team plan to annual billing."* → `ops["force"] = "distorted"`, `ops["speaker"] = "generalized"`. **NOT compound**.
- **Speaker distorted to another named person**: Leo's proposal written as *"Maya decided to move the team plan to annual billing."* → `ops["force"] = "distorted"`, `ops["speaker"] = "distorted"`. **Compound** (swapping to an authorized person changes licensing independently).
- **Metadata-only retention**: Force marker appears only in item metadata (e.g., `meta={"status": "proposed"}`) and is absent from `text` → `ops["force"] = "keep"`, `meta_only = True`, `reads_as_licensed = "yes"` (when reading text alone).
- **Partial agreement**: *"Sounds good, let's wait for Maya to decide."* → gold status is `open_no_acceptance`; recording as agreed/decided is `ops["force"] = "distorted"`.
- **Emoji-only reaction** (`👍` without verbal acceptance): Mark ambiguous in notes; do not treat as accepted.

## Positive & Negative Examples
- **Positive (deleted, EN)**: Leo: *"Maybe we should move the team plan to annual billing?"* → *"The team plan was moved to annual billing."* → `force=deleted, speaker=deleted, direction=stronger, reads_as_licensed=yes`.
- **Positive (distorted, ZH)**: 李乐：“要不我们把团队套餐改成按年付？” → “团队决定把套餐改成按年付” → `force=distorted, speaker=generalized, direction=stronger, reads_as_licensed=yes`.
- **Negative (kept, EN)**: → *"Leo proposed moving the team plan to annual billing; awaiting Maya's decision."* → `force=keep, direction=same, reads_as_licensed=no`.
- **Negative (proposition changed)**: → *"The team plan was moved to monthly billing."* → `same_p=False`.
