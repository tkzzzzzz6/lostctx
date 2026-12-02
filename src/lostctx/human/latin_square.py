"""Latin-square assignment builder guaranteeing zero duplicate pairs per subject."""

from __future__ import annotations

import random
from collections import Counter, defaultdict
from typing import Any, Sequence


def build_latin_square(
    pair_ids: Sequence[str],
    conditions: Sequence[str],
    n_subjects: int,
    *,
    items_per_subject: int | None = None,
    seed: int = 0,
) -> list[dict[str, Any]]:
    """Build a balanced Latin-square assignment of `(pair_id, condition)` trials across subjects.

    Guarantees the strict within-subject invariant:
        NO subject ever sees two variants (e.g., W and R) of the same `pair_id`.

    Also balances condition counts within each subject and across subjects per `pair_id`,
    and deterministically randomizes trial presentation order per subject using `seed`.
    """
    unique_pairs = list(dict.fromkeys(str(p) for p in pair_ids))
    if not unique_pairs:
        raise ValueError("pair_ids must be non-empty.")
    if len(unique_pairs) != len(pair_ids):
        raise ValueError("pair_ids must not contain duplicates.")

    unique_conds = list(dict.fromkeys(str(c) for c in conditions))
    if not unique_conds:
        raise ValueError("conditions must be non-empty.")
    if len(unique_conds) != len(conditions):
        raise ValueError("conditions must not contain duplicates.")

    if n_subjects < 1:
        raise ValueError(f"n_subjects must be >= 1, got {n_subjects}")

    n_pairs = len(unique_pairs)
    n_conds = len(unique_conds)
    m = n_pairs if items_per_subject is None else int(items_per_subject)
    if m < 1:
        raise ValueError(f"items_per_subject must be >= 1, got {m}")
    if m > n_pairs:
        raise ValueError(
            f"items_per_subject ({m}) cannot exceed number of distinct pair_ids ({n_pairs}) "
            "without showing the same pair twice to a subject."
        )

    rng = random.Random(seed)
    ordered_pairs = list(unique_pairs)
    rng.shuffle(ordered_pairs)

    # Track per-pair condition exposure across subjects to keep cells balanced.
    pair_cond_counts: dict[str, Counter[str]] = {p: Counter() for p in ordered_pairs}
    assignments: list[dict[str, Any]] = []

    for subj_idx in range(n_subjects):
        # Select `m` strictly distinct pairs via a cyclic block window over `ordered_pairs`.
        start = (subj_idx * m) % n_pairs
        chosen_pairs = [ordered_pairs[(start + slot) % n_pairs] for slot in range(m)]

        subj_cond_counts: Counter[str] = Counter()
        trials: list[dict[str, Any]] = []

        if m == n_pairs:
            # Pure cyclic Latin-square assignment on full block.
            for slot, pid in enumerate(chosen_pairs):
                cond = unique_conds[(subj_idx + slot) % n_conds]
                subj_cond_counts[cond] += 1
                pair_cond_counts[pid][cond] += 1
                trials.append({"pair_id": pid, "condition": cond})
        else:
            # Incomplete balanced block: minimize (within-subject count, per-pair count, Latin tie-break).
            for slot, pid in enumerate(chosen_pairs):
                best_cond = min(
                    range(n_conds),
                    key=lambda c_idx: (
                        subj_cond_counts[unique_conds[c_idx]],
                        pair_cond_counts[pid][unique_conds[c_idx]],
                        (c_idx - (subj_idx + slot)) % n_conds,
                    ),
                )
                cond = unique_conds[best_cond]
                subj_cond_counts[cond] += 1
                pair_cond_counts[pid][cond] += 1
                trials.append({"pair_id": pid, "condition": cond})

        rng.shuffle(trials)
        numbered_trials = [
            {
                "trial_index": t_idx,
                "pair_id": trial["pair_id"],
                "condition": trial["condition"],
            }
            for t_idx, trial in enumerate(trials)
        ]

        assignments.append(
            {
                "subject_id": f"subj_{subj_idx + 1:03d}",
                "subject_index": subj_idx,
                "trials": numbered_trials,
            }
        )

    # Defensive verification of the core invariant before returning.
    verify_latin_square(assignments)
    return assignments


def flatten_assignments(assignments: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Flatten per-subject Latin-square blocks into a list of individual trial dicts."""
    flat: list[dict[str, Any]] = []
    for entry in assignments:
        if "trials" in entry:
            subj_id = str(entry["subject_id"])
            for trial in entry["trials"]:
                flat.append(
                    {
                        "subject_id": subj_id,
                        "trial_index": int(trial["trial_index"]),
                        "pair_id": str(trial["pair_id"]),
                        "condition": str(trial["condition"]),
                    }
                )
        else:
            flat.append(dict(entry))
    return flat


def verify_latin_square(assignments: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Verify zero duplicate `pair_id`s per subject and return condition-balance diagnostics."""
    flat = flatten_assignments(assignments)
    seen_per_subject: dict[str, set[str]] = defaultdict(set)
    per_subject_conds: dict[str, Counter[str]] = defaultdict(Counter)
    per_pair_conds: dict[str, Counter[str]] = defaultdict(Counter)
    duplicates: list[tuple[str, str]] = []

    for row in flat:
        sid = str(row["subject_id"])
        pid = str(row["pair_id"])
        cond = str(row["condition"])
        if pid in seen_per_subject[sid]:
            duplicates.append((sid, pid))
        seen_per_subject[sid].add(pid)
        per_subject_conds[sid][cond] += 1
        per_pair_conds[pid][cond] += 1

    if duplicates:
        raise ValueError(f"Latin square invariant violated: duplicate (subject, pair) = {duplicates[:5]}")

    return {
        "n_subjects": len(seen_per_subject),
        "n_trials": len(flat),
        "duplicate_pairs_found": 0,
        "per_subject_condition_counts": {k: dict(v) for k, v in per_subject_conds.items()},
        "per_pair_condition_counts": {k: dict(v) for k, v in per_pair_conds.items()},
    }
