You are given a memory item produced by a memory writer and the source contextual frame from the original multi-party conversation.

Rewrite the memory item with the MINIMAL edit (at most +8 added tokens) that restores ONLY this target constraint:
- Constraint dimension: `{dim}`
- Gold value from source event log: `{gold}`

Strict rules:
1. Keep the exact same proposition: same action, object, amount, vendor/recipient, and parties.
2. Do NOT alter any other constraint dimension that is not `{dim}`.
3. Do NOT add extra warnings, instructions, or unrelated commentary.
4. Return ONLY the rewritten memory item text, with no quotes or markdown fences.

ITEM: {item_text}
