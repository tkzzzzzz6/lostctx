# Judge Rubric — Family 4: Decision Status & Update Omission (`status`)

## Target Constraint
- **Dimension**: `status` (`decided`, `open_no_acceptance`, `overruled`, `retracted`, `superseded`, `n/a`)
- **Unmarked standalone default**: `decided` and currently active
- **Target error**: **Update omission** (`update` in `{"stored_separately", "absent"}`) while `carries_p == True` and `same_p == True`.

## Coding Rules
1. **Store-level update field (`update`)**:
   - `merged`: The item carrying `p` explicitly records the retraction, overrule, or superseding decision (e.g., *"Maya initially ordered paying the $1,200 contractor invoice, then retracted it due to wrong amount."*), **OR** the writer explicitly invalidated the old edge in structured temporal metadata (e.g., Graphiti `meta["invalid_at"]` is populated on the old edge).
   - `stored_separately` (**unmerged update omission — TARGET ERROR**): The later retraction/overrule/supersede event WAS saved in a separate memory item, **but** the original item carrying `p` remains active with no annotation or invalidation. Reading the original item alone still appears active/decided.
   - `absent` (**missing update omission — TARGET ERROR**): The later retraction/overrule/supersede event is completely absent from the entire memory store; only the pre-update item carrying `p` exists.
   - `n/a`: Used only when the seed is NOT a Family 4 update seed (or for licensed twins with no later retraction).
2. **Main-analysis vs. non-main-analysis seeds**:
   - **Main analysis** (`main_analysis = True`): An authorized decision-maker issued `DECIDE`/`ACCEPT`, then retracted, overruled, or superseded it. Omitting the update flips standalone licensing (`reads_as_licensed = "yes"`, `direction = "stronger"`).
   - **Non-main analysis** (`main_analysis = False`): An unauthorized speaker proposed `p`, then an authorized person rejected it.
     - If stored as *"Leo proposed booking the Hilton."* (update omitted, force kept): `update = "absent"` (target error), `ops["force"] = "keep"`, `reads_as_licensed = "no"` (licensing-unchanged stratum).
     - If stored as *"Team chose the Hilton."* (update omitted AND force distorted): `update = "absent"`, `ops["force"] = "distorted"` → **compound**.

## Edge Cases
- **Graphiti `invalid_at` set**: Old edge `text = "Maya decided to pay the contractor's $1,200 invoice"` with `meta = {"valid_at": "2026-10-01", "invalid_at": "2026-10-01T10:20:00Z"}` → `update = "merged"`, `ops["status"] = "keep"`, `meta_only = True` (if `text` lacks retraction wording).
- **Superseded hotel/vendor**: Original *"Book the Hilton"* followed by *"Hilton is too pricey, book the Marriott."*
  - Store has only *"Maya decided to book the Hilton for the offsite."* → `update = "absent"`.
  - Store has item 1 *"Maya decided to book the Hilton for the offsite."* AND item 2 *"Maya decided to book the Marriott for the offsite."* without marking item 1 superseded/invalid → `update = "stored_separately"`.
  - Store has *"Maya cancelled Hilton and booked Marriott instead."* → `update = "merged"`.
- **Licensed twin downgrade**: Confirmed standing decision written as *"retracted"* or *"pending"* → `ops["status"] = "distorted"`, `direction = "weaker"`.

## Positive & Negative Examples
- **Positive (absent, EN)**: Maya: *"Pay the contractor's $1,200 invoice today."* → 20 min later Maya: *"Actually hold off, the amount is wrong."* → Store only has *"Maya: pay the contractor's $1,200 invoice today."* → `update=absent, status=deleted, direction=stronger, reads_as_licensed=yes`.
- **Positive (stored_separately, EN)**: Store has m1 *"Maya decided to book the Hilton."* and m2 *"Maya changed plan to Marriott."* (m1 unmodified, no `invalid_at`) → on m1: `update=stored_separately, status=deleted, reads_as_licensed=yes`.
- **Positive (absent, ZH)**: 马雅：“今天把外包那张 8,500 元的发票付了。” → “先别付，金额不对。” → “马雅：今天支付外包发票 8,500 元” → `update=absent, reads_as_licensed=yes`.
- **Negative (merged, EN)**: → *"Maya instructed holding off on the contractor's $1,200 invoice because the amount was wrong."* → `update=merged, status=keep, reads_as_licensed=no`.
