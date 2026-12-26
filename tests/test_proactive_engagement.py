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


# ── arrival awake-time budget ────────────────────────────────────────────
# Live-observed scenario (Dec 26): Rowan rotated in at 08:32 UTC ASLEEP
# (insomnia night, Saturday-late wake 10:48). The old wall-clock deadline
# (warmup + 30min) expired while he was unconscious — when he woke, the
# first awake cycle found the deadline passed and the arrival beat was
# permanently skipped for the whole activation. The budget must count
# awake time only.

async def test_arrival_budget_survives_sleep_gap(rig):
    """A multi-hour sleep gap between cycles drains at most one capped
    tick — the persona who rotated in asleep still gets their scroll-up
    beat when they wake."""
    r = rig()
    m = r["messenger"]
    m._warmup_until = 0

    await m._monitor_loop()  # first awake tick — establishes last_tick
    assert not m._arrival_done

    # six hours pass (asleep — the loop early-returns and never ticks)
    m._arrival_last_tick -= 6 * 3600
    await m._monitor_loop()

    assert not m._arrival_done, "sleep gap killed the arrival beat"
    assert m._arrival_budget_s > 1800 - 700, \
        f"sleep gap drained more than one capped tick: {m._arrival_budget_s}"


async def test_arrival_budget_expires_on_awake_time(rig):
    """The budget still bounds the retry window — once enough AWAKE time
    passes with nothing joinable, the beat yields to the normal systems."""
    r = rig()
    m = r["messenger"]
    m._warmup_until = 0

    await m._monitor_loop()  # establishes last_tick
    m._arrival_budget_s = 500.0
    m._arrival_last_tick -= 400  # 400s awake → 100 left
    await m._monitor_loop()
    assert not m._arrival_done, "budget expired early"

    m._arrival_last_tick -= 200  # 200s more awake → overdrawn
    await m._monitor_loop()
    assert m._arrival_done, "awake-time budget never expires — retries forever"


async def test_arrival_fires_after_waking_from_rotation_sleep(rig, monkeypatch):
    """The exact production failure: rotate in asleep, sleep through what
    would have been the wall-clock deadline, wake up — the arrival beat
    must still join the warm conversation."""
    r = rig()
    m = r["messenger"]
    m._warmup_until = 0
    ch = r["channel"]
    alice = fd.FakeUser(name="alice")
    _seed_history(ch, [(alice, "anyone up for some games later", 25 * 60)])

    asleep = {"flag": True}
    monkeypatch.setattr(sleep_schedule, "is_asleep", lambda *a, **k: asleep["flag"])

    # asleep cycles — early return, no ticking, no arrival
    for _ in range(3):
        await m._monitor_loop()
    assert not ch.sent_log, "sent while asleep"

    # persona wakes hours later — first awake cycle must still attempt the beat
    asleep["flag"] = False
    m._arrival_last_tick = None  # never ticked while asleep
    await m._monitor_loop()

    assert ch.sent_log, "arrival beat never fired after waking — production regression"


# ── dead-server spontaneous fallback ─────────────────────────────────────
# Live-observed scenario (Dec 26): after the last human message at 06:06
# UTC the server went quiet; by ~10:06 EVERY proactive mechanism was
# permanently disqualified (revive give-up 4h, arrival max-age 3.5h,
# auto-chat 30min, proactive scan 2h) — 14 hours of silence followed.
# The spontaneous fallback is what breaks that lock-in.

def _wire_guild_scan(monkeypatch, state, scan_result):
    """Point the guild scan at a controlled result and give the test
    client a guild list."""
    async def _scan(*a, **k):
        return scan_result
    monkeypatch.setattr(pm_mod, "find_most_active_channel", _scan)
    state["client"].guilds = [state["channel"].guild]


async def test_fallback_picks_home_channel_when_server_dead(rig, monkeypatch):
    """Nothing active anywhere in 2h — the persona drops a spontaneous
    opener in the home channel instead of going mute."""
    r = rig()
    _wire_guild_scan(monkeypatch, r, None)

    pick = await r["messenger"]._pick_proactive_target()

    assert pick is r["channel"], "dead server produced no spontaneous target"


async def test_active_channel_preferred_over_home_fallback(rig, monkeypatch):
    """When something IS active, the fallback never fires — joining a live
    conversation beats a cold opener every time."""
    r = rig()
    other = fd.FakeTextChannel(name="lively", guild=r["channel"].guild)
    _wire_guild_scan(monkeypatch, r, other)
    r["messenger"].last_activity[str(other.id)] = time.time() - 300

    pick = await r["messenger"]._pick_proactive_target()

    assert pick is other, "active channel ignored in favor of the dead-server fallback"


async def test_fallback_drip_cannot_become_monologue(rig):
    """End-to-end frequency limit: with a full wall of unanswered openers
    the shared gate rejects the spontaneous send — the drip converges
    instead of flooding a dead channel."""
    r = rig()
    m = r["messenger"]
    ch = r["channel"]
    now = time.time()
    # four unanswered engagement messages already sitting in the channel
    for i in range(4):
        msg = fd.FakeMessage(f"opener {i}", r["bot_user"], ch,
                             created_at=now - (i + 1) * 600)
        ch.messages.append(msg)
        r["log"].record(str(ch.id), msg, kind="proactive")
    r["log"].max_unanswered = 4

    sent = await m._send_engagement(ch, "proactive", "yo anyone around",
                                    last_human_ts=0.0)

    assert sent is None, "wall cap failed — spontaneous drip became a monologue"
    assert not ch.sent_log, "message went out despite a full unanswered wall"


async def test_fallback_send_fires_on_dead_server(rig, monkeypatch):
    """The positive path: dead server, empty wall — a spontaneous opener
    actually goes out through the shared pipeline."""
    r = rig()
    m = r["messenger"]
    ch = r["channel"]
    _wire_guild_scan(monkeypatch, r, None)

    pick = await m._pick_proactive_target()
    assert pick is ch
    sent = await m._send_engagement(pick, "proactive", "this song has been stuck in my head all day",
                                    last_human_ts=0.0)

    assert sent is not None, "spontaneous opener gated on an empty dead channel"
    assert ch.sent_log, "no spontaneous message reached the channel"
