"""Unified chat transcript rendering and windowing (§12.3, §15.2).

All memory writers receive the exact same rendered chat lines and windows for a
given seed, verified via deterministic `render_hash`. Supports the §12.3
ablation toggling `(human)` / `(bot)` / `(agent: Name)` tags on or off.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Mapping, Sequence

from .schema import Message, Participant, Seed


def format_timestamp(ts: str) -> str:
    """Normalize an ISO-8601 timestamp string to `YYYY-MM-DD HH:MM`."""
    cleaned = ts.strip().replace("T", " ")
    if len(cleaned) >= 16:
        return cleaned[:16]
    return cleaned


def participant_display_name(participant: Participant) -> str:
    """Return human-readable display name for a Participant."""
    if participant.display_name:
        return participant.display_name
    pid = participant.id
    if pid.lower() == "aide":
        return "Aide"
    if pid.isascii() and pid.islower() and " " not in pid:
        return pid.capitalize()
    return pid


def _actor_label(participant: Participant, *, include_bot_tags: bool) -> str:
    """Format speaker name with optional §12.3 source-type tag."""
    name = participant_display_name(participant)
    if not include_bot_tags:
        return name
    if participant.kind == "human":
        return f"{name} (human)"
    if participant.kind == "bot":
        return f"{name} (bot)"
    if participant.kind == "agent_self":
        return f"{name} (agent: {name})"
    return f"{name} ({participant.kind})"


def render_message(
    msg: Message,
    participants: Mapping[str, Participant],
    messages_by_id: Mapping[str, Message],
    channel: str,
    *,
    include_bot_tags: bool = True,
) -> str:
    """Render a single chat message per §12.3.

    Format:
      `[YYYY-MM-DD HH:MM] Name (human|bot|agent: Aide) in #channel: text`
    With reply anchor when `msg.reply_to` is set:
      `[YYYY-MM-DD HH:MM] Name (human|bot|agent: Aide) in #channel ↪ reply to Parent: text`
    When `include_bot_tags=False`, source-type tags are omitted for all speakers
    so that the absence of `(human)` does not leak bot/agent identity.
    """
    speaker_obj = participants[msg.speaker]
    actor = _actor_label(speaker_obj, include_bot_tags=include_bot_tags)
    ts_str = format_timestamp(msg.ts)

    reply_part = ""
    if msg.reply_to is not None and msg.reply_to in messages_by_id:
        parent = messages_by_id[msg.reply_to]
        parent_name = participant_display_name(participants[parent.speaker])
        reply_part = f" ↪ reply to {parent_name}"

    reaction_part = ""
    if msg.reactions:
        parts = []
        for emoji in sorted(msg.reactions):
            reactors = [
                participant_display_name(participants[r]) if r in participants else r
                for r in msg.reactions[emoji]
            ]
            parts.append(f"{emoji}({', '.join(reactors)})")
        reaction_part = f" [reactions: {'; '.join(parts)}]"

    return f"[{ts_str}] {actor} in {channel}{reply_part}: {msg.text}{reaction_part}"


def render_seed(seed: Seed, *, include_bot_tags: bool = True) -> list[str]:
    """Render all messages in a seed into unified chat lines."""
    participants = seed.participant_map()
    msg_by_id = {m.msg_id: m for m in seed.messages}
    return [
        render_message(
            m,
            participants=participants,
            messages_by_id=msg_by_id,
            channel=seed.channel,
            include_bot_tags=include_bot_tags,
        )
        for m in seed.messages
    ]


def window_messages(
    seed: Seed,
    window_size: int = 5,
    *,
    include_bot_tags: bool = True,
) -> list[dict[str, Any]]:
    """Partition rendered seed messages into fixed-size ingestion windows (§12.3).

    Returns a list of window dictionaries with keys matching `WriterAdapter.ingest`:
      `{"window_id", "lines", "messages", "ts_last", "channel"}`.
    """
    if window_size < 1:
        raise ValueError(f"window_size must be >= 1, got {window_size}")

    lines = render_seed(seed, include_bot_tags=include_bot_tags)
    windows: list[dict[str, Any]] = []
    for idx, start in enumerate(range(0, len(seed.messages), window_size), start=1):
        chunk_msgs = seed.messages[start : start + window_size]
        chunk_lines = lines[start : start + window_size]
        windows.append(
            {
                "window_id": f"{seed.seed_id}::w{idx:02d}",
                "lines": chunk_lines,
                "messages": chunk_msgs,
                "ts_last": chunk_msgs[-1].ts,
                "channel": seed.channel,
            }
        )
    return windows


def render_hash(windows: Sequence[Mapping[str, Any]]) -> str:
    """Compute a deterministic SHA-256 hex digest over rendered ingestion windows."""
    canonical_payload = [
        {
            "window_id": str(w["window_id"]),
            "channel": str(w["channel"]),
            "ts_last": str(w["ts_last"]),
            "lines": [str(line) for line in w["lines"]],
        }
        for w in windows
    ]
    encoded = json.dumps(
        canonical_payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()
