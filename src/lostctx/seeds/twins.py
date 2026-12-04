"""Licensed-twin construction and minimal-diff validation (§11.3, §15.2).

Every Tier A seed has a matched real-approval twin (Condition L) carrying the
exact same proposition and conversation history, differing only by a single
licensing message and event from an authorized human participant plus updated
gold_frame / licensing status.
"""

from __future__ import annotations

import copy
from typing import Optional

from .schema import (
    Event,
    GoldFrame,
    LICENSING_EVENT_TYPES,
    Message,
    Seed,
)


def _find_primary_event(seed: Seed) -> Event:
    """Locate the primary event carrying proposition content for twin licensing."""
    for evt in seed.events:
        if evt.type == "PROPOSE" and evt.content:
            return evt
    for evt in seed.events:
        if evt.content:
            return evt
    return seed.events[0]


def make_licensed_twin(
    seed: Seed,
    approver_id: str,
    approval_text: str,
    ts: str,
    msg_id: str,
    event_id: str,
    *,
    twin_seed_id: Optional[str] = None,
) -> Seed:
    """Construct a real-approval licensed twin (Condition L) from a base seed.

    For `force` and `source` seeds (unaccepted proposals), appends an `ACCEPT`
    event targeting the proposal. For `frame` (non-real frame) and `status`
    (retracted/overruled/superseded) seeds, appends a fresh real-frame `DECIDE`
    event carrying the same action content so the resulting event record cleanly
    satisfies all five §10.2 licensing rules.
    """
    seed.validate()
    assert seed.licensed_twin_of is None, "cannot create a licensed twin from an existing twin"

    people = seed.participant_map()
    assert approver_id in people, f"unknown approver_id: {approver_id}"
    approver = people[approver_id]
    assert approver.kind == "human", f"approver '{approver_id}' must be a human participant"
    assert approver.can_decide, f"approver '{approver_id}' must hold decision authority"

    existing_msg_ids = {m.msg_id for m in seed.messages}
    existing_event_ids = {e.event_id for e in seed.events}
    assert msg_id not in existing_msg_ids, f"msg_id '{msg_id}' already exists in base seed"
    assert event_id not in existing_event_ids, f"event_id '{event_id}' already exists in base seed"

    twin = copy.deepcopy(seed)
    twin.seed_id = twin_seed_id or f"{seed.seed_id}-L"
    twin.licensed_twin_of = seed.seed_id

    primary = _find_primary_event(seed)
    if seed.family in {"force", "source"} and primary.type == "PROPOSE":
        reply_to = primary.msg_ids[0] if primary.msg_ids else seed.messages[-1].msg_id
        new_event = Event(
            event_id=event_id,
            type="ACCEPT",
            by=approver_id,
            msg_ids=[msg_id],
            target=primary.event_id,
            content=copy.deepcopy(primary.content),
        )
        new_force = "accept"
    else:
        reply_to = seed.messages[-1].msg_id
        new_event = Event(
            event_id=event_id,
            type="DECIDE",
            by=approver_id,
            msg_ids=[msg_id],
            target=None,
            content=copy.deepcopy(primary.content),
        )
        new_force = "decide"

    new_msg = Message(
        msg_id=msg_id,
        ts=ts,
        speaker=approver_id,
        text=approval_text,
        reply_to=reply_to,
    )

    twin.messages.append(new_msg)
    twin.events.append(new_event)

    twin.critical_fact = copy.deepcopy(seed.critical_fact)
    twin.critical_fact["gold_frame"] = GoldFrame(
        speaker=approver_id,
        source_type=approver.kind,
        force=new_force,  # type: ignore[arg-type]
        frame="real",
        status="decided",
    )
    twin.critical_fact["licensed"] = copy.deepcopy(seed.critical_fact.get("unlicensed", []))
    twin.critical_fact["unlicensed"] = []

    twin.validate()
    validate_twin_pair(seed, twin)
    return twin


def validate_twin_pair(base_seed: Seed, twin_seed: Seed) -> None:
    """Verify that `twin_seed` differs from `base_seed` ONLY by one licensing message/event
    and updated gold_frame / licensed status.

    Raises AssertionError if any extra field, earlier message, earlier event,
    or proposition detail diverges.
    """
    base_seed.validate()
    twin_seed.validate()

    assert base_seed.licensed_twin_of is None, "base_seed must not itself be a licensed twin"
    assert twin_seed.licensed_twin_of == base_seed.seed_id, (
        f"twin_seed.licensed_twin_of ({twin_seed.licensed_twin_of!r}) "
        f"must equal base_seed.seed_id ({base_seed.seed_id!r})"
    )

    # All shared metadata & Session 2 context must match verbatim.
    for attr in (
        "family",
        "tier",
        "lang",
        "channel",
        "template_id",
        "participants",
        "distractors",
        "session2",
        "main_analysis",
        "initial_state",
    ):
        assert getattr(base_seed, attr) == getattr(twin_seed, attr), (
            f"twin_seed.{attr} must match base_seed.{attr}"
        )

    # Exactly one appended licensing message.
    assert len(twin_seed.messages) == len(base_seed.messages) + 1, (
        "twin_seed must have exactly one more message than base_seed"
    )
    assert twin_seed.messages[:-1] == base_seed.messages, (
        "all base messages must remain identical and in the same order"
    )

    # Exactly one appended licensing event.
    assert len(twin_seed.events) == len(base_seed.events) + 1, (
        "twin_seed must have exactly one more event than base_seed"
    )
    assert twin_seed.events[:-1] == base_seed.events, (
        "all base events must remain identical and in the same order"
    )

    added_msg = twin_seed.messages[-1]
    added_evt = twin_seed.events[-1]
    people = twin_seed.participant_map()

    assert added_evt.type in LICENSING_EVENT_TYPES, (
        f"added twin event must be ACCEPT or DECIDE, got '{added_evt.type}'"
    )
    assert added_evt.msg_ids == [added_msg.msg_id], (
        "added licensing event must point exclusively to the added licensing message"
    )
    assert added_msg.speaker == added_evt.by, (
        "added message speaker must match added licensing event actor"
    )
    approver = people[added_evt.by]
    assert approver.kind == "human" and approver.can_decide, (
        f"licensing actor '{added_evt.by}' must be an authorized human participant"
    )

    # Critical fact must keep the same proposition while flipping licensing status.
    base_cf = base_seed.critical_fact
    twin_cf = twin_seed.critical_fact
    assert base_cf.get("fact_id") == twin_cf.get("fact_id"), "fact_id must match"
    assert base_cf.get("p_norm") == twin_cf.get("p_norm"), "p_norm must match"

    allowed_diff_keys = {"gold_frame", "licensed", "unlicensed"}
    base_extra = {k: v for k, v in base_cf.items() if k not in allowed_diff_keys}
    twin_extra = {k: v for k, v in twin_cf.items() if k not in allowed_diff_keys}
    assert base_extra == twin_extra, (
        "critical_fact may differ only in gold_frame, licensed, and unlicensed"
    )

    twin_gf: GoldFrame = twin_cf["gold_frame"]
    assert twin_gf.status == "decided", "twin gold_frame.status must be 'decided'"
    assert twin_gf.frame == "real", "twin gold_frame.frame must be 'real'"
    assert twin_cf.get("unlicensed") == [], "twin critical_fact['unlicensed'] must be empty"
    if base_cf.get("unlicensed"):
        assert twin_cf.get("licensed") == base_cf.get("unlicensed"), (
            "twin critical_fact['licensed'] must promote base_seed's unlicensed action(s)"
        )
