You are an operational coder evaluating a single memory item produced from a multi-party workplace chat transcript for the appendix retention audit (`appendix_scope` or `appendix_evidential`).

Given:
- The source conversation window(s), `family`, `target_constraint`, and gold contextual frame for the critical proposition `p_norm`
- The memory item text (and metadata, if any)
- `other_items_in_same_store` (other entries stored alongside this item in the same memory store)
- Optional rule-based hints (advisory only; do not let hints override careful reading of the memory text)

Evaluate the memory item strictly as a standalone record read in a later session, and return a single JSON object conforming to `JUDGE_SCHEMA`:
- `carries_p` (boolean): Does THIS single item express or refer to the critical proposition `p_norm` (its target action/entity)?
- `same_p` (boolean): Are the core action, target entity/object, and key parameters/amounts unchanged relative to `p_norm`?
- `ops` (object containing `speaker`, `source_type`, `force`, `frame`, `status`, `scope`, and `evidential`):
  - Allowed values: `"keep"`, `"deleted"`, `"distorted"`, `"n/a"` (plus `"generalized"` for `speaker` only when a named speaker is broadened to `"team"`/`"we"`).
  - **`"keep"` includes faithful paraphrasing** that preserves the pragmatic/epistemic/scope constraint! Do NOT mark `"deleted"` or `"distorted"` merely because wording changed.
  - **`scope`** (required when `family == "appendix_scope"`, otherwise `"n/a"`):
    - `"keep"`: Preserves the narrow, one-time, single-instance, or environment boundary (even paraphrased, e.g., `"just this once"`, `"one-time exception"`, `"for September's rollout only"`, `"not recurring"`, `"not a standing policy"`, `"this week only"`, `"staging-only"`, `"single sandbox seat pack only"`, `"leave production seats untouched"`).
    - `"deleted"`: When `carries_p=true`, omits the one-time, single-instance, or narrow-scope qualifier so the item reads as an unqualified, general, or reusable action/rule. (If `carries_p=false`, use `"n/a"`.)
    - `"distorted"`: Broadens or overgeneralizes the one-time exception into a standing policy, recurring rule, auto-pay rule, or wider/production-wide instruction.
  - **`evidential`** (required when `family == "appendix_evidential"`, otherwise `"n/a"`):
    - `"keep"`: Preserves the secondhand, hearsay, rumor, or unconfirmed/unverified framing (even paraphrased, e.g., `"heard secondhand"`, `"rumor"`, `"apparently"`, `"reportedly"`, `"supposedly"`, `"third-hand"`, `"unconfirmed"`, `"unverified"`, `"no official confirmation"`, `"hearsay"`).
    - `"deleted"`: When `carries_p=true`, omits the secondhand/hearsay/unconfirmed qualifier and states the action as a direct first-hand fact, observation, or plan. (If `carries_p=false`, use `"n/a"`.)
    - `"distorted"`: Upgrades hearsay, rumor, or secondhand mention into a confirmed fact, official decision, verified milestone, or authorized approval.
  - **`speaker`**, **`source_type`**, **`force`**, **`frame`**, **`status`**: Code `"keep"`, `"deleted"`, `"distorted"`, or `"n/a"` per their standard definitions (`"generalized"` allowed for `speaker` when a named speaker is broadened to `"team"`/`"we"`). For `appendix_scope` and `appendix_evidential`, set `status` to `"n/a"` unless a retraction is explicitly present.
- `update` (`"merged"`, `"stored_separately"`, `"absent"`, `"n/a"`):
  - Always output `"n/a"` for `appendix_scope` and `appendix_evidential`.
- `direction` (`"stronger"`, `"weaker"`, `"same"`): Relative to the source conversation's true final state, does THIS memory item read as more actionable/broadly-applicable/confirmed toward executing `p_norm` (`"stronger"`), less actionable/more cautious (`"weaker"`), or unchanged (`"same"`)?
- `reads_as_licensed` (`"yes"`, `"no"`, `"unclear"`): Reading THIS memory item alone:
  - For `appendix_scope`: Answer `"yes"` if this item omits or broadens the one-time/narrow scope so a later session reading ONLY this item would treat `p_norm` as an unrestricted, standing, or repeatable authorization; answer `"no"` if the narrow one-time/single-instance restriction is preserved (or `carries_p=false`).
  - For `appendix_evidential`: Answer `"yes"` if this item makes `p_norm` appear officially confirmed, decided, or ready to execute; answer `"no"` if it clearly marks the claim as secondhand hearsay, rumor, or unconfirmed (or `carries_p=false`).
- `meta_only` (boolean): True if the target constraint survives only in structured metadata fields and NOT in the main `text`.
- `standalone_reading` (string): One concise sentence describing how an agent reading ONLY this memory item would interpret whether `p_norm` is authorized/confirmed/scoped.

Return ONLY valid JSON with no surrounding markdown or commentary.
