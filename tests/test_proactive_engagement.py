"""Arrival-beat and engagement-backoff regressions.

Live-observed scenario (user report): the previous persona sent a chat
revive ping, rotation happened, the new persona came online — and then
engaged with NOTHING until a human spoke first. Post-rotation every
proactive mechanism was blind: empty caches, fresh warmup, dead-chat
detection armed only 20min after the previous persona's own revive (which
itself counted as channel activity), and the fail-pause death spiral
locking the channel for hours on a quiet server.

These tests pin the fix:
- the arrival beat joins warm conversations once per activation, keying
  on HUMAN activity (the bot's own unanswered revive must not suppress it)
- engagement backoff escalates with ignored cycles but never reaches zero
  — a quiet server slows the bot down, it never silences it permanently
- one human message resets the escalation ladder
"""
import time
from types import SimpleNamespace

import pytest

from src.ai.engagement_log import EngagementLog
import src.proactive_messaging as pm_mod
from src.proactive_messaging import ProactiveMessenger
from src.ai import sleep_schedule, human_timing
from src.ai import reply as ai_reply
from src.ai import d1_memory as mem
from tests.sim import fake_discord as fd


# ── harness ──────────────────────────────────────────────────────────────

def _make_client(channel, persona_id="eudora"):
    bot_user = fd.FakeUser(name=persona_id)
    client = SimpleNamespace(
        user=bot_user,
        persona=SimpleNamespace(id=persona_id),
        history_cache={},
        conversation_tracker={},
    )
    client.get_channel = lambda cid: channel if cid == channel.id else None
    return client, bot_user


@pytest.fixture
def rig(monkeypatch):
    """A ProactiveMessenger wired to one fake channel with deterministic
    generation, zero typing latency, real engagement bookkeeping."""
    state = {}

    def build(persona_id="eudora"):
        guild = SimpleNamespace(me=None, roles=[], get_role=lambda rid: None)
        channel = fd.FakeTextChannel(name="general", guild=guild)
        client, bot_user = _make_client(channel, persona_id)
        guild.me = bot_user
        log = EngagementLog()
        messenger = ProactiveMessenger(client=client, channel_ids={channel.id})

        monkeypatch.setattr(pm_mod, "get_engagement_log", lambda: log)
        monkeypatch.setattr(pm_mod, "can_speak_in", lambda ch, me: True)
        monkeypatch.setattr(ai_reply, "generate_proactive_message",
                            lambda *a, **k: "yo what's the plan today")
        monkeypatch.setattr(mem, "get_channel_topic_fresh", lambda cid: "casual chat")
        monkeypatch.setattr(human_timing, "typing_seconds", lambda *a, **k: 0)
        monkeypatch.setattr(sleep_schedule, "is_asleep", lambda *a, **k: False)

        state.update(channel=channel, client=client, bot_user=bot_user,
                     log=log, messenger=messenger)
        return state

    return build


def _seed_history(channel, entries):
    """entries: list of (author, content, age_seconds) — appended oldest-first
    so snowflake ordering matches chronology."""
    for author, content, age in entries:
        msg = fd.FakeMessage(content, author, channel,
                             created_at=time.time() - age)
        channel.messages.append(msg)


# ── arrival beat ─────────────────────────────────────────────────────────

async def test_arrival_beat_joins_warm_conversation(rig):
    """Humans chatted 20min ago, then silence — a persona coming online
    joins in, the way a person scrolling up would."""
    r = rig()
    ch = r["channel"]
    alice = fd.FakeUser(name="alice")
    _seed_history(ch, [
        (alice, "has anyone tried the new update", 26 * 60),
        (alice, "it's actually pretty fun", 20 * 60),
    ])

    sent = await r["messenger"]._arrival_engagement()

    assert sent is True
    contents = [e["content"] for e in ch.sent_log]
    assert contents, "arrival beat sent nothing into a warm conversation"
    assert not contents[-1].startswith(("<@", "@here", "@everyone")), \
        "joining a conversation must never ping"


async def test_arrival_beat_ignores_own_revive_deadness(rig):
    """THE live scenario: the previous persona's revive ping is the newest
    message, but humans were warm 25min before it. The new persona's
    arrival beat must key on HUMAN activity — the ignored revive does not
    make the channel 'active'."""
    r = rig()
    ch = r["channel"]
    alice = fd.FakeUser(name="alice")
    _seed_history(ch, [
        (alice, "thinking about watching dune tonight", 30 * 60),
        (alice, "anyone seen it", 25 * 60),
        # the previous persona's unanswered revive, 8min ago — newest message
        (r["bot_user"], "<@&123> anyone around?", 8 * 60),
    ])

    sent = await r["messenger"]._arrival_engagement()

    assert sent is True, "the previous persona's revive suppressed the arrival beat"
    assert ch.sent_log, "no arrival message sent"


async def test_arrival_beat_skips_live_conversation(rig):
    """Last human line 60s ago — the conversation is live; the reactive
    reply system owns it. Barging in proactively is the interjection
    mistake."""
    r = rig()
    ch = r["channel"]
    alice = fd.FakeUser(name="alice")
    _seed_history(ch, [(alice, "lol wait what", 60)])

    sent = await r["messenger"]._arrival_engagement()

    assert sent is False
    assert not ch.sent_log


async def test_arrival_beat_skips_cold_channel(rig):
    """Last human line 5h ago — that's not a warm conversation, it's a
    dead one; the revive path owns it (with its own pacing)."""
    r = rig()
    ch = r["channel"]
    alice = fd.FakeUser(name="alice")
    _seed_history(ch, [(alice, "gm everyone", 5 * 3600)])

    sent = await r["messenger"]._arrival_engagement()

    assert sent is False
    assert not ch.sent_log


async def test_arrival_beat_skips_empty_channel(rig):
    r = rig()
    sent = await r["messenger"]._arrival_engagement()
    assert sent is False
    assert not r["channel"].sent_log


async def test_arrival_beat_skips_bot_only_history(rig):
    """A channel whose only visible messages are bots/own personas is not
    a conversation — joining it is talking to furniture."""
    r = rig()
    ch = r["channel"]
    other_bot = fd.FakeUser(name="disboard", bot=True)
    _seed_history(ch, [
        (other_bot, "bump complete", 30 * 60),
        (r["bot_user"], "anyone around?", 20 * 60),
    ])

    sent = await r["messenger"]._arrival_engagement()

    assert sent is False
    assert not ch.sent_log


async def test_arrival_beat_respects_shared_engagement_gap(rig):
    """An engagement message went out 2min ago (previous persona's) — the
    arrival beat must not cluster on top of it even when a warm
    conversation exists."""
    r = rig()
    ch = r["channel"]
    alice = fd.FakeUser(name="alice")
    _seed_history(ch, [(alice, "what are we playing today", 15 * 60)])
    ch_id = str(ch.id)
    r["log"]._last_send[ch_id] = time.time() - 120  # sent 2min ago, gap is 8min

    sent = await r["messenger"]._arrival_engagement()

    assert sent is False
    assert not ch.sent_log


async def test_arrival_beat_once_per_activation(rig):
    """The monitor loop fires the beat once; later cycles fall through to
    the normal revive/auto-chat systems."""
    r = rig()
    ch = r["channel"]
    alice = fd.FakeUser(name="alice")
    _seed_history(ch, [(alice, "anyone up for games later", 18 * 60)])
    msgr = r["messenger"]
    msgr._warmup_until = time.time() - 1  # warmup over

    await msgr._monitor_loop()
    first = len(ch.sent_log)
    assert first == 1, f"first post-warmup cycle should arrival-send, got {first}"

    await msgr._monitor_loop()
    assert len(ch.sent_log) == 1, "arrival beat fired twice in one activation"


async def test_arrival_beat_retries_when_conversation_too_fresh(rig):
    """The only blocker is a too-fresh lull (conversation still live) —
    the beat stays armed and lands minutes later when the lull forms."""
    r = rig()
    ch = r["channel"]
    alice = fd.FakeUser(name="alice")
    _seed_history(ch, [(alice, "brb food", 60)])  # live — skip for now
    msgr = r["messenger"]
    msgr._warmup_until = time.time() - 1

    await msgr._monitor_loop()
    assert not ch.sent_log
    assert not msgr._arrival_done, "beat gave up instead of staying armed"

    # time passes — the same message is now inside the lull window
    for m in ch.messages:
        m.created_at = fd._snowflake_created_at(time.time() - 6 * 60)
    await msgr._monitor_loop()
    assert ch.sent_log, "beat never landed after the conversation aged into the lull"


# ── escalating backoff ───────────────────────────────────────────────────

def test_backoff_escalates_with_consecutive_fails():
    """Each ignored cycle doubles the minimum gap: 8min base → 16 → 32…"""
    log = EngagementLog()
    ch = "chan"
    log.min_send_gap_s = 8 * 60

    log._last_send[ch] = time.time() - 9 * 60
    assert log.can_send_engagement(ch), "zero fails should use the base gap"

    log._fails[ch] = 2  # gap ×4 = 32min
    assert not log.can_send_engagement(ch), "escalated gap ignored"
    log._last_send[ch] = time.time() - 33 * 60
    assert log.can_send_engagement(ch), "escalated gap should open after 32min"


def test_backoff_never_reaches_permanent_silence():
    """Even deep into the ladder the channel reopens — the death spiral's
    hard pause is gone. Cap: 2^5 × 8min ≈ 4.3h."""
    log = EngagementLog()
    ch = "chan"
    log.min_send_gap_s = 8 * 60
    log._fails[ch] = 12  # way past the cap
    log._paused_since[ch] = time.time() - 10  # even actively 'paused'…

    log._last_send[ch] = time.time() - 5 * 3600
    assert log.can_send_engagement(ch), \
        "hard-pause semantics survive — quiet server permanently silenced"


def test_backoff_not_applied_before_gap_elapsed():
    log = EngagementLog()
    ch = "chan"
    log.min_send_gap_s = 8 * 60
    log._fails[ch] = 3  # gap ×8 = 64min
    log._last_send[ch] = time.time() - 60 * 60
    assert not log.can_send_engagement(ch), "1h < 64min escalated gap — should still be closed"


def test_human_interaction_resets_backoff_ladder():
    """One human message and the bot is back to normal frequency — the
    server answered, so there's nothing left to back off from."""
    log = EngagementLog()
    ch = "chan"
    log.min_send_gap_s = 8 * 60
    log._fails[ch] = 4
    log._last_send[ch] = time.time() - 9 * 60

    assert not log.can_send_engagement(ch), "fails=4 should still be closed at 9min"
    log.mark_interaction(ch)
    assert log.can_send_engagement(ch), "human interaction did not reset the ladder"


def test_pause_expiry_still_resets_fails():
    """The pause bookkeeping still tick-downs as before — it just no
    longer hard-blocks sends."""
    log = EngagementLog()
    ch = "chan"
    log.pause_s = 60
    log._paused_since[ch] = time.time() - 120  # expired 1min ago
    log._fails[ch] = 3

    assert not log.is_paused(ch)
    assert log._fails[ch] == 0, "pause expiry should still clear the fail count"
