"""Addressee resolution for multi-party chat — "are you talking to me?"

Research basis
--------------
The conversational-analysis literature is unambiguous about what separates
humans from bots in group chat: addressee recognition is a *structural*
problem, not a textual one. Elsner & Charniak ("You Talking to Me?", 2008)
and the follow-up disentanglement work (Kummerfeld et al. 2019) show the
dominant features are time gaps, speaker-turn patterns and directedness —
content features only help marginally. The EMNLP-2024 multi-party-hangover
diagnosis confirms it for LLMs: response selection can rely on text, but
addressee recognition requires the structural dimension. Robotics addressee
work adds the key behavioral finding: the biggest win is *not taking a turn
when not addressed* — wrongful interjection is far more visible than a
missed chance to speak.

This module implements the structural layer, memory-only and cheap enough
for the per-message hot path:

1. pair-completion — a question/address explicitly aimed at the sender by
   another user creates an adjacency pair; the sender's next message
   completes it and belongs to that pair, including any counter-question
   ("i'm 22 and you" answers ali's "how old are you?" — it is NOT an open
   question to the room).
2. vocative-binding — a speaker who just addressed someone by name, mention
   or reply-button keeps addressing them in immediate follow-ups
   ("hey! mr. alien" → "how are you?" is one act of addressing, not two
   independent messages).
3. dyad-alternation — two non-bot users trading rapid turns are inside
   their own exchange; their open questions are for each other, and a third
   party answering them is visibly butting in. Crucially, bot turns are
   excluded from the alternation count: the bot's own interjection must not
   "reset" the foreign dyad and license further interjections.

Escape hatches keep the persona alive rather than mute: explicit invocation
of the bot always wins, channel-broadcast markers ("guys", "anyone") break
binding, threads expire with silence, and medium-confidence cases only
dampen the ambient roll — humans occasionally do join a dyad, they just
don't answer questions meant for someone else.
"""
from __future__ import annotations

import re
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Optional, FrozenSet


# ── Windows (seconds) ─────────────────────────────────────────────────────
TURN_WINDOW_S = 150.0      # structural memory per channel
PAIR_WINDOW_S = 120.0      # a question aimed at you stays open this long
VOCATIVE_WINDOW_S = 75.0   # follow-ups inherit the last explicit addressee
DYAD_MAX_GAP_S = 90.0      # alternation gaps above this dissolve the dyad
DYAD_MIN_TURNS = 4         # alternating human turns needed for a dyad
BURST_GAP_S = 45.0         # silence beyond this lapses an ongoing exchange


# ── Content markers ───────────────────────────────────────────────────────
# Channel-broadcast frames: the message is for the room even mid-dyad.
# Deliberately conservative — "someone"/"people" appear in dyad speech too
# often to be safe frame-breakers.
_BROADCAST_RE = re.compile(
    r"\b(?:guys|everyone|everybody|yall|ya'll|you guys|you all|anyone|"
    r"anybody|any one|any1)\b")

# Reciprocal counter-questions — inherently directed at the current
# exchange partner, never free-floating. "how are you?" is NOT one: the
# trailing "you?" only counts when the whole message is a short elliptical
# that doesn't itself start with a question word.
_COUNTER_Q_RE = re.compile(
    r"\b(?:and|what about|how about)\s+(?:you|u|ya)\b|"
    r"\bwby\b|\bwbu\b|\bhbu\b|\bhby\b")

_COUNTER_Q_TRAILING = re.compile(r"(?:^|[\s,!.])(?:you|u|ya)\?\s*$")

_QUESTION_STARTERS = re.compile(
    r"^\W*(?:who|what|when|where|why|how|which|whose|is|are|was|were|"
    r"do|does|did|can|could|would|should|will|shall|may|am|have|has|got)\b")


def is_question_text(text: str) -> bool:
    t = (text or "").strip().lower()
    if not t:
        return False
    return "?" in t or bool(_QUESTION_STARTERS.match(t))


def is_broadcast_text(text: str) -> bool:
    return bool(_BROADCAST_RE.search((text or "").lower()))


def has_counter_question(text: str) -> bool:
    t = (text or "").lower()
    if _COUNTER_Q_RE.search(t):
        return True
    # Trailing bare "you?"/"u?" — a reciprocal only when the message is a
    # short elliptical ("good, u?", "i'm 22 you?") and not itself a full
    # question ("how are you?").
    if _COUNTER_Q_TRAILING.search(t):
        words = t.split()
        if len(words) <= 5 and not _QUESTION_STARTERS.match(t):
            return True
    return False


@dataclass
class Turn:
    author_id: int
    ts: float
    directed_at: FrozenSet[int] = frozenset()
    is_question: bool = False
    is_bot_side: bool = False
    is_broadcast: bool = False
    message_id: int = 0


@dataclass
class Verdict:
    """Structural guess at who an open message is really for.

    tier:
      "open"   — no foreign-thread evidence; normal behavior
      "medium" — probably inside someone else's exchange; dampen hard
      "high"   — confidently part of a foreign dyad/pair; stay silent
    """
    tier: str = "open"
    signal: str = ""
    partner_id: Optional[int] = None
    detail: str = ""

    @property
    def foreign(self) -> bool:
        return self.tier in ("medium", "high")

    def reason(self) -> str:
        if not self.foreign:
            return "open-floor"
        return f"foreign-thread ({self.signal}{self.detail})"


class AddresseeTracker:
    """Per-channel rolling turn log + structural resolution."""

    def __init__(self):
        self._turns = defaultdict(lambda: deque(maxlen=24))

    # ── ingestion ─────────────────────────────────────────────────────
    def observe(self, ch_id: str, author_id: int, ts: float = None,
                directed_at=(), content: str = "",
                is_bot_side: bool = False, message_id: int = 0) -> None:
        """Record one turn. Must see EVERY message — including the bot's
        own — or the structural picture is wrong."""
        mid = int(message_id or 0)
        if mid and any(t.message_id == mid for t in self._turns[str(ch_id)]):
            return   # exact re-delivery — already logged
        self._turns[str(ch_id)].append(Turn(
            author_id=int(author_id),
            ts=ts if ts is not None else time.time(),
            directed_at=frozenset(int(i) for i in (directed_at or ())),
            is_question=is_question_text(content),
            is_bot_side=is_bot_side,
            is_broadcast=is_broadcast_text(content),
            message_id=mid,
        ))

    def _recent(self, ch_id: str, now: float):
        cutoff = now - TURN_WINDOW_S
        ch_id = str(ch_id)
        turns = self._turns.get(ch_id)
        if not turns:
            return []
        recent = [t for t in turns if t.ts >= cutoff]
        if not recent and len(self._turns) > 200:
            # Dead channel in a long-lived process — drop the key so the
            # defaultdict doesn't grow one entry per channel forever.
            self._turns.pop(ch_id, None)
        return recent

    # ── resolution ────────────────────────────────────────────────────
    def resolve(self, ch_id: str, sender_id: int, content: str,
                now: float = None, *, invokes_bot: bool = False,
                bot_ids=frozenset(), exclude_mid: int = 0) -> Verdict:
        """Who is this open (un-directed) message really for?

        `invokes_bot` must be True when the message explicitly invokes the
        bot (mention / reply-to-bot / bot's name) — explicit invocation
        always breaks out of any foreign thread. `exclude_mid` is the
        message being resolved: callers usually log every message as it
        arrives, before the reply funnel runs — the message itself must not
        count as its own prior context."""
        now = now if now is not None else time.time()
        sender_id = int(sender_id)
        bot_ids = frozenset(int(i) for i in (bot_ids or ()))
        text = content or ""

        # Explicit bot invocation and room-broadcast frames always escape
        # thread binding — a human can step out of a dyad at will.
        if invokes_bot:
            return Verdict("open", "invokes-bot")
        if is_broadcast_text(text):
            return Verdict("open", "broadcast-frame")

        turns = [t for t in self._recent(ch_id, now)
                 if not (exclude_mid and t.message_id == exclude_mid)]
        if not turns:
            return Verdict("open", "no-context")

        # ── 1. Pair-completion ────────────────────────────────────────
        # Someone else's turn explicitly addressed the sender and the
        # exchange has not lapsed since: this message is the answer half of
        # that adjacency pair. Counter-questions inside it ("and you") bind
        # to the pair partner — they are never open questions to the room.
        # The pair survives the sender's own intervening messages as long
        # as the exchange stays contiguous (people split "i'm 22" / "and
        # you?" across messages constantly); a pause longer than the burst
        # gap, or the pair window expiring, lapses it.
        pair_cutoff = now - PAIR_WINDOW_S
        chain_ts = now
        for t in sorted(turns, key=lambda x: x.ts, reverse=True):
            if t.ts < pair_cutoff:
                break
            if t.author_id == sender_id:
                # The sender's own burst must be contiguous — once they go
                # quiet past the burst gap, whatever was open before has
                # lapsed and their new message is a fresh floor opening.
                if chain_ts - t.ts > BURST_GAP_S:
                    break
                chain_ts = t.ts
                continue
            if t.is_bot_side or t.author_id in bot_ids:
                continue   # the bot neither opens nor closes foreign pairs
            if sender_id in t.directed_at:
                # Reaching the opening question — answer latency is bounded
                # by the pair window itself, not the burst gap.
                return Verdict(
                    "high", "pair-completion", t.author_id,
                    f" answering #{t.author_id}")
            # third-party noise: invisible to the pair's continuity

        # ── 2. Vocative-binding ───────────────────────────────────────
        # The sender's own latest turn explicitly addressed a non-bot user
        # and nothing since re-aimed them: rapid follow-ups inherit that
        # addressee. "hey! mr. alien" / "how are you?" is one addressing act.
        voc_cutoff = now - VOCATIVE_WINDOW_S
        own_turns = [t for t in turns if t.author_id == sender_id]
        if own_turns:
            latest_own = own_turns[-1]
            if latest_own.ts >= voc_cutoff and not latest_own.is_broadcast:
                foreign_targets = {
                    i for i in latest_own.directed_at
                    if i not in bot_ids and i != sender_id}
                if foreign_targets and not invokes_bot:
                    partner = sorted(foreign_targets)[0]
                    return Verdict(
                        "high", "vocative-binding", partner,
                        f" continuing address to #{partner}")

        # ── 3. Dyad-alternation ───────────────────────────────────────
        # Two non-bot humans trading rapid turns are inside their own
        # exchange. Bot-side turns are EXCLUDED from the count — an
        # unacknowledged bot interjection must not dissolve the dyad and
        # license the next one (the self-reinforcing interjection loop).
        human_turns = [
            t for t in turns
            if not t.is_bot_side and t.author_id not in bot_ids]
        if len(human_turns) >= DYAD_MIN_TURNS:
            tail = human_turns[-DYAD_MIN_TURNS:]
            participants = {t.author_id for t in tail}
            if len(participants) == 2 and sender_id in participants:
                gaps_ok = all(
                    (b.ts - a.ts) <= DYAD_MAX_GAP_S
                    for a, b in zip(tail, tail[1:]))
                if gaps_ok:
                    partner = next(
                        i for i in participants if i != sender_id)
                    strictly_alternating = all(
                        a.author_id != b.author_id
                        for a, b in zip(tail, tail[1:]))
                    if strictly_alternating and (
                            is_question_text(text)
                            or has_counter_question(text)):
                        # Asking/answering inside a live rapid dyad — the
                        # worst possible interjection target.
                        return Verdict(
                            "high", "dyad-alternation", partner,
                            f" rapid exchange with #{partner}")
                    return Verdict(
                        "medium", "dyad-alternation", partner,
                        f" rapid exchange with #{partner}")

        return Verdict("open", "no-binding")

    # ── maintenance ───────────────────────────────────────────────────
    def drop_channel(self, ch_id: str) -> None:
        self._turns.pop(str(ch_id), None)

    def clear(self) -> None:
        self._turns.clear()


# Singleton — structural state is per-process, like msg_cache.
_tracker = AddresseeTracker()


def get_tracker() -> AddresseeTracker:
    return _tracker
