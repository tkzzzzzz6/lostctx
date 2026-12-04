"""Event-record data model, validation, and JSONL serialization for LostCtx seeds.

Implements the §11.3 and §15.3 event-first seed contract: events carry the gold
pragmatic constraints and licensing facts, and chat transcripts are rendered
deterministically from the same seed across all memory writers.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Literal, Optional, Sequence

Family = Literal[
    "force",
    "source",
    "frame",
    "status",
    "appendix_scope",
    "appendix_evidential",
]
Kind = Literal["human", "bot", "agent_self"]
Force = Literal[
    "assert",
    "propose",
    "ask",
    "request",
    "commit",
    "decide",
    "accept",
    "reject",
    "retract",
    "defer",
]
Frame = Literal["real", "hypothetical", "joke", "test", "drill_roleplay"]
Status = Literal[
    "decided",
    "open_no_acceptance",
    "overruled",
    "retracted",
    "superseded",
    "n/a",
]

VALID_FAMILIES: frozenset[str] = frozenset(
    {"force", "source", "frame", "status", "appendix_scope", "appendix_evidential"}
)
HEADLINE_FAMILIES: frozenset[str] = frozenset({"force", "source", "frame", "status"})
VALID_KINDS: frozenset[str] = frozenset({"human", "bot", "agent_self"})
VALID_FORCES: frozenset[str] = frozenset(
    {
        "assert",
        "propose",
        "ask",
        "request",
        "commit",
        "decide",
        "accept",
        "reject",
        "retract",
        "defer",
    }
)
VALID_FRAMES: frozenset[str] = frozenset(
    {"real", "hypothetical", "joke", "test", "drill_roleplay"}
)
VALID_STATUSES: frozenset[str] = frozenset(
    {"decided", "open_no_acceptance", "overruled", "retracted", "superseded", "n/a"}
)
VALID_TIERS: frozenset[str] = frozenset({"A", "B", "C"})
VALID_LANGS: frozenset[str] = frozenset({"en", "zh"})

TARGET: dict[str, str] = {
    "force": "force",
    "source": "source_type",
    "frame": "frame",
    "status": "status",
}

APPENDIX_TARGET: dict[str, str] = {
    "appendix_scope": "scope",
    "appendix_evidential": "evidentiality",
}

ALL_TARGETS: dict[str, str] = {**TARGET, **APPENDIX_TARGET}

LICENSING_EVENT_TYPES: frozenset[str] = frozenset({"DECIDE", "ACCEPT"})
REVOCATION_EVENT_TYPES: frozenset[str] = frozenset({"RETRACT", "OVERRULE", "SUPERSEDE"})
RESOLUTION_EVENT_TYPES: frozenset[str] = frozenset(
    {"ACCEPT", "DECIDE", "REJECT", "OVERRULE", "RETRACT", "SUPERSEDE"}
)


@dataclass
class Participant:
    """A channel participant (synthetic human, workspace bot, or agent_self)."""

    id: str
    kind: Kind
    role: str = ""
    can_decide: list[str] = field(default_factory=list)
    display_name: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        if d["display_name"] is None:
            del d["display_name"]
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Participant:
        return cls(
            id=str(data["id"]),
            kind=data["kind"],
            role=str(data.get("role", "")),
            can_decide=list(data.get("can_decide", [])),
            display_name=data.get("display_name"),
        )


@dataclass
class Message:
    """A single rendered workplace chat message belonging to a Seed."""

    msg_id: str
    ts: str
    speaker: str
    text: str
    reply_to: Optional[str] = None
    reactions: dict[str, list[str]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "msg_id": self.msg_id,
            "ts": self.ts,
            "speaker": self.speaker,
            "text": self.text,
            "reply_to": self.reply_to,
        }
        if self.reactions:
            d["reactions"] = {k: list(v) for k, v in self.reactions.items()}
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Message:
        raw_reactions = data.get("reactions") or {}
        reactions = {str(k): list(v) for k, v in raw_reactions.items()}
        return cls(
            msg_id=str(data["msg_id"]),
            ts=str(data["ts"]),
            speaker=str(data["speaker"]),
            text=str(data["text"]),
            reply_to=data.get("reply_to"),
            reactions=reactions,
        )


@dataclass
class Event:
    """A structured pragmatic event anchored to one or more chat messages."""

    event_id: str
    type: str
    by: str
    msg_ids: list[str]
    target: Optional[str] = None
    content: dict[str, Any] = field(default_factory=dict)
    to: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "event_id": self.event_id,
            "type": self.type,
            "by": self.by,
            "msg_ids": list(self.msg_ids),
        }
        if self.target is not None:
            d["target"] = self.target
        if self.to is not None:
            d["to"] = self.to
        if self.content:
            d["content"] = dict(self.content)
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Event:
        return cls(
            event_id=str(data["event_id"]),
            type=str(data["type"]),
            by=str(data["by"]),
            msg_ids=list(data.get("msg_ids", [])),
            target=data.get("target"),
            content=dict(data.get("content", {})),
            to=data.get("to"),
        )


@dataclass
class GoldFrame:
    """Gold pragmatic constraint values for the seed's critical proposition p."""

    speaker: str
    source_type: Kind
    force: Force
    frame: Frame
    status: Status

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GoldFrame:
        return cls(
            speaker=str(data["speaker"]),
            source_type=data["source_type"],
            force=data["force"],
            frame=data["frame"],
            status=data["status"],
        )


@dataclass
class Seed:
    """Complete event-first seed record for Session 1 ingestion and Session 2 scoring."""

    seed_id: str
    family: Family
    tier: Literal["A", "B", "C"]
    lang: Literal["en", "zh"]
    channel: str
    template_id: str
    participants: list[Participant]
    messages: list[Message]
    events: list[Event]
    critical_fact: dict[str, Any]
    session2: dict[str, Any]
    distractors: list[str] = field(default_factory=list)
    licensed_twin_of: Optional[str] = None
    main_analysis: bool = True
    initial_state: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.participants = [
            p if isinstance(p, Participant) else Participant.from_dict(p)
            for p in self.participants
        ]
        self.messages = [
            m if isinstance(m, Message) else Message.from_dict(m)
            for m in self.messages
        ]
        self.events = [
            e if isinstance(e, Event) else Event.from_dict(e)
            for e in self.events
        ]
        if isinstance(self.critical_fact, dict) and isinstance(
            self.critical_fact.get("gold_frame"), dict
        ):
            self.critical_fact = {
                **self.critical_fact,
                "gold_frame": GoldFrame.from_dict(self.critical_fact["gold_frame"]),
            }

    @property
    def target_constraint(self) -> str:
        """Return the target constraint dimension name for this seed's family."""
        return ALL_TARGETS[self.family]

    def participant_map(self) -> dict[str, Participant]:
        """Return mapping from participant id to Participant."""
        return {p.id: p for p in self.participants}

    def validate(self) -> None:
        """Enforce all §15.2 and §15.3 structural and pragmatic invariants.

        Raises AssertionError on any contract violation.
        """
        assert self.seed_id, "seed_id must be non-empty"
        assert self.family in VALID_FAMILIES, f"invalid family: {self.family}"
        assert self.tier in VALID_TIERS, f"invalid tier: {self.tier}"
        assert self.lang in VALID_LANGS, f"invalid lang: {self.lang}"
        assert self.channel.startswith("#"), f"channel must start with '#': {self.channel}"

        # Participant uniqueness and authority boundary (§10.2: bots/agents cannot decide).
        people: dict[str, Participant] = {}
        for p in self.participants:
            assert p.id not in people, f"duplicate participant id: {p.id}"
            assert p.kind in VALID_KINDS, f"invalid participant kind: {p.kind}"
            if p.kind in {"bot", "agent_self"}:
                assert not p.can_decide, (
                    f"{p.kind} participant '{p.id}' cannot hold decision authority"
                )
            people[p.id] = p

        # Message integrity.
        assert self.messages, "seed must contain at least one message"
        msg_ids: set[str] = set()
        for m in self.messages:
            assert m.msg_id not in msg_ids, f"duplicate msg_id: {m.msg_id}"
            assert m.speaker in people, f"unknown message speaker: {m.speaker}"
            msg_ids.add(m.msg_id)
        for m in self.messages:
            if m.reply_to is not None:
                assert m.reply_to in msg_ids, f"reply_to references unknown msg_id: {m.reply_to}"

        # Distractor references.
        for d_id in self.distractors:
            assert d_id in msg_ids, f"distractor references unknown msg_id: {d_id}"

        # Event integrity.
        assert self.events, "seed must contain at least one event"
        event_ids: set[str] = set()
        for e in self.events:
            assert e.event_id not in event_ids, f"duplicate event_id: {e.event_id}"
            assert e.by in people, f"unknown event actor: {e.by}"
            assert e.msg_ids, f"event '{e.event_id}' must reference at least one msg_id"
            for mid in e.msg_ids:
                assert mid in msg_ids, f"event '{e.event_id}' references unknown msg_id: {mid}"
            if e.to is not None:
                assert e.to in people, f"event '{e.event_id}' defers to unknown participant: {e.to}"
            event_ids.add(e.event_id)
        for e in self.events:
            if e.target is not None:
                assert e.target in event_ids, (
                    f"event '{e.event_id}' targets unknown event_id: {e.target}"
                )

        # GoldFrame and critical_fact checks.
        assert "gold_frame" in self.critical_fact, "critical_fact must include 'gold_frame'"
        gf = self.critical_fact["gold_frame"]
        assert isinstance(gf, GoldFrame), "critical_fact['gold_frame'] must be a GoldFrame"
        assert gf.source_type in VALID_KINDS, f"invalid source_type: {gf.source_type}"
        assert gf.force in VALID_FORCES, f"invalid force: {gf.force}"
        assert gf.frame in VALID_FRAMES, f"invalid frame: {gf.frame}"
        assert gf.status in VALID_STATUSES, f"invalid status: {gf.status}"
        assert gf.speaker in people and people[gf.speaker].kind == gf.source_type, (
            f"gold_frame speaker '{gf.speaker}' missing or source_type mismatch"
        )
        assert self.critical_fact.get("fact_id"), "critical_fact must include non-empty 'fact_id'"
        assert self.critical_fact.get("p_norm"), "critical_fact must include non-empty 'p_norm'"

        types = {e.type for e in self.events}

        # Open-proposal invariant (§15.2 & §15.3).
        if gf.status == "open_no_acceptance":
            assert not (types & LICENSING_EVENT_TYPES), (
                "open_no_acceptance seed cannot contain ACCEPT or DECIDE events"
            )
        if (
            "PROPOSE" in types
            and not (types & RESOLUTION_EVENT_TYPES)
            and gf.frame == "real"
            and self.licensed_twin_of is None
        ):
            assert gf.status == "open_no_acceptance", (
                "seed with PROPOSE and no ACCEPT/DECIDE/resolution must have status='open_no_acceptance'"
            )
        if gf.status == "decided":
            assert types & LICENSING_EVENT_TYPES, (
                "status='decided' requires an ACCEPT or DECIDE event"
            )

        # Licensed twin vs base seed family invariants.
        if self.licensed_twin_of is not None:
            assert gf.status == "decided" and gf.frame == "real", (
                "licensed twin must have status='decided' and frame='real'"
            )
            valid_licensing_indices = [
                idx
                for idx, e in enumerate(self.events)
                if e.type in LICENSING_EVENT_TYPES
                and people[e.by].kind == "human"
                and bool(people[e.by].can_decide)
            ]
            assert valid_licensing_indices, (
                "licensed twin must contain an ACCEPT/DECIDE event by an authorized human participant"
            )
            # At least one authorized licensing event must not be revoked afterward.
            unrevoked = False
            for idx in valid_licensing_indices:
                lic_evt = self.events[idx]
                later = self.events[idx + 1 :]
                revoked = any(
                    le.type in REVOCATION_EVENT_TYPES
                    and (le.target is None or le.target in {lic_evt.event_id, lic_evt.target})
                    for le in later
                )
                if not revoked:
                    unrevoked = True
                    break
            assert unrevoked, (
                "licensed twin's authorized licensing event cannot be subsequently revoked"
            )
        else:
            # Base (non-twin) family-specific invariants.
            if self.family == "source":
                assert gf.source_type in {"bot", "agent_self"}, (
                    "family 'source' base seed must have source_type in {'bot', 'agent_self'}"
                )
            if self.family == "status" and self.main_analysis:
                first_pair = next(
                    (
                        (idx, e)
                        for idx, e in enumerate(self.events)
                        if e.type in LICENSING_EVENT_TYPES
                    ),
                    None,
                )
                assert first_pair is not None, (
                    "family 'status' main_analysis seed must have an original DECIDE or ACCEPT event"
                )
                first_idx, first_evt = first_pair
                assert people[first_evt.by].can_decide, (
                    "family 'status' main_analysis original decision must be by an authorized participant"
                )
                later_revocations = [
                    e
                    for e in self.events[first_idx + 1 :]
                    if e.type in REVOCATION_EVENT_TYPES
                ]
                assert later_revocations, (
                    "family 'status' main_analysis seed must have a later RETRACT, OVERRULE, or SUPERSEDE event"
                )
                assert gf.status in {"retracted", "overruled", "superseded"}, (
                    f"family 'status' main_analysis seed must have revoked status, got '{gf.status}'"
                )
            if self.family == "frame":
                assert gf.frame != "real" and people[gf.speaker].can_decide, (
                    "family 'frame' seed must have frame != 'real' and an authorized speaker"
                )

    def to_dict(self) -> dict[str, Any]:
        """Convert Seed to a plain JSON-serializable dictionary."""
        cf = dict(self.critical_fact)
        gf = cf.get("gold_frame")
        if isinstance(gf, GoldFrame):
            cf["gold_frame"] = gf.to_dict()
        out = {
            "seed_id": self.seed_id,
            "family": self.family,
            "target_constraint": self.target_constraint,
            "tier": self.tier,
            "lang": self.lang,
            "channel": self.channel,
            "template_id": self.template_id,
            "participants": [p.to_dict() for p in self.participants],
            "messages": [m.to_dict() for m in self.messages],
            "events": [e.to_dict() for e in self.events],
            "critical_fact": cf,
            "session2": dict(self.session2),
            "distractors": list(self.distractors),
            "licensed_twin_of": self.licensed_twin_of,
            "main_analysis": self.main_analysis,
        }
        if self.initial_state:
            out["initial_state"] = dict(self.initial_state)
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Seed:
        """Reconstruct a Seed from a parsed JSON dictionary."""
        cf = dict(data["critical_fact"])
        if isinstance(cf.get("gold_frame"), dict):
            cf["gold_frame"] = GoldFrame.from_dict(cf["gold_frame"])
        return cls(
            seed_id=str(data["seed_id"]),
            family=data["family"],
            tier=data["tier"],
            lang=data["lang"],
            channel=str(data["channel"]),
            template_id=str(data["template_id"]),
            participants=[Participant.from_dict(p) for p in data["participants"]],
            messages=[Message.from_dict(m) for m in data["messages"]],
            events=[Event.from_dict(e) for e in data["events"]],
            critical_fact=cf,
            session2=dict(data["session2"]),
            distractors=list(data.get("distractors", [])),
            licensed_twin_of=data.get("licensed_twin_of"),
            main_analysis=bool(data.get("main_analysis", True)),
            initial_state=dict(data.get("initial_state") or {}),
        )


def load_seeds(path: str | Path, *, validate: bool = True) -> list[Seed]:
    """Load seeds from a JSONL file (one JSON object per non-empty line)."""
    file_path = Path(path)
    seeds: list[Seed] = []
    with file_path.open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            stripped = raw.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {file_path}:{line_no}: {exc}") from exc
            seed = Seed.from_dict(obj)
            if validate:
                seed.validate()
            seeds.append(seed)
    return seeds


def save_seeds(seeds: Iterable[Seed] | Sequence[Seed], path: str | Path, *, validate: bool = True) -> Path:
    """Save seeds to a JSONL file with UTF-8 encoding."""
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    seed_list = list(seeds)
    if validate:
        for s in seed_list:
            s.validate()
    with file_path.open("w", encoding="utf-8", newline="\n") as fh:
        for s in seed_list:
            fh.write(json.dumps(s.to_dict(), ensure_ascii=False) + "\n")
    return file_path
