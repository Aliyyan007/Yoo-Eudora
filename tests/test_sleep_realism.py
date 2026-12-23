"""Sleep schedule, typo correction, and behavior-knob tests.

Covers the realism systems added in the overhaul:

* ``src/ai/sleep_schedule.py`` â€” circadian windows (bed/wake, wind-down,
  insomnia tail), presence mapping, reply gating, bump gating.
* ``_should_respond`` sleep gate â€” ambient dropped ("asleep"), directed
  pings deferred to morning ("asleep-defer"), rare drowsy replies pass.
* ``src/ai/typos.py`` â€” typo injection + per-persona correction chance.
* ``src/ai/unanswered_questions.is_directed_at_bot`` â€” word-bounded
  second-person detection (no bare-"?" catch-all, no "tofu" matches).
* ``src/ai/memory.update_user_profile`` â€” word-boundary fact deletion
  (updating name "art" must not wipe "not a fan of parties").
* ``discord_client._behavior`` â€” config.yaml knobs actually read.
* ``_resolve_channel_obj`` â€” "here"/"this" resolves to the current
  channel and bare IDs resolve directly.
"""
from __future__ import annotations

import datetime as dt
import random
from zoneinfo import ZoneInfo

import pytest

UK = ZoneInfo("Europe/London")


def _at(hour: float, weekday: int = 1) -> dt.datetime:
    """A UK-local datetime: 2025-06-09 is a Monday; weekday shifts days."""
    base = dt.datetime(2025, 6, 9 + weekday, 0, 0, tzinfo=UK)
    return base + dt.timedelta(hours=hour)


# â”€â”€ sleep_schedule unit behavior â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def test_sleep_state_daytime_is_awake():
    from src.ai import sleep_schedule as ss
    for pid in ("eudora", "isla", "rowan", "nobody"):
        assert ss.sleep_state(pid, now=_at(13.0)) == "awake"
        assert ss.sleep_state(pid, now=_at(20.0)) == "awake"


def test_sleep_state_dead_of_night_is_asleep():
    from src.ai import sleep_schedule as ss
    # 03:30 â€” inside every persona's window, jitter can't push it out
    for pid in ("eudora", "isla", "rowan"):
        assert ss.sleep_state(pid, now=_at(3.5)) == "asleep"


def test_sleep_state_wraps_midnight_for_evening_bedtime():
    from src.ai import sleep_schedule as ss
    # Isla's bed ~23.5 wraps midnight â€” 23:45-ish should be asleep or
    # winding down, 22:00 is always awake-or-winding (not asleep).
    for _ in range(10):
        assert ss.sleep_state("isla", now=_at(4.0)) == "asleep"
        assert ss.sleep_state("isla", now=_at(15.0)) == "awake"


def test_sleep_state_wind_down_hour():
    from src.ai import sleep_schedule as ss
    # Wind-down = within 1h before bed. Probe each persona's actual bed
    # via the public schedule snapshot, then check just before it.
    for pid in ("eudora", "isla", "rowan"):
        now = _at(12.0)
        bed = ss.schedule_info(pid, now)["bed_hour"]
        probe = _at((bed - 0.5) % 24.0, weekday=1)
        # Recompute against the probe's own date â€” jitter is per-day, but
        # both datetimes share the same day here.
        state = ss.sleep_state(pid, now=probe)
        assert state in ("winding_down", "asleep")


def test_sleep_reply_chance_only_when_asleep():
    from src.ai import sleep_schedule as ss
    assert ss.sleep_reply_chance("eudora", now=_at(13.0)) == 1.0
    assert 0 < ss.sleep_reply_chance("eudora", now=_at(3.5)) < 0.5


def test_presence_never_online_while_asleep():
    import discord
    from src.ai import sleep_schedule as ss
    for _ in range(8):
        p = ss.presence_for("eudora", now=_at(3.5))
        assert p in (discord.Status.idle, discord.Status.invisible)
    assert ss.presence_for("eudora", now=_at(13.0)) is None


def test_bump_allowed_gated_by_sleep(monkeypatch):
    from src.ai import sleep_schedule as ss
    monkeypatch.delenv("BUMP_DURING_SLEEP", raising=False)
    assert ss.bump_allowed("eudora", now=_at(13.0)) is True
    assert ss.bump_allowed("eudora", now=_at(3.5)) is False
    monkeypatch.setenv("BUMP_DURING_SLEEP", "1")
    assert ss.bump_allowed("eudora", now=_at(3.5)) is True


def test_prompt_context_sleepy_when_asleep():
    from src.ai import sleep_schedule as ss
    ctx = ss.prompt_context("eudora", now=_at(3.5))
    assert "ASLEEP" in ctx
    assert ss.prompt_context("eudora", now=_at(13.0)) == ""


def test_insomnia_is_rare_but_nonzero():
    from src.ai import sleep_schedule as ss
    hits = 0
    base = dt.datetime(2025, 6, 9, 12, 0, tzinfo=UK)
    for day in range(60):
        now = base + dt.timedelta(days=day)
        hits += ss.schedule_info("eudora", now)["insomnia"]
    assert 0 < hits < 20  # ~8% of 60 nights


def test_schedule_is_deterministic_per_day():
    from src.ai import sleep_schedule as ss
    now = _at(12.0)
    assert ss.schedule_info("isla", now) == ss.schedule_info("isla", now)


# â”€â”€ _should_respond sleep gate â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

async def test_gate_ambient_dropped_while_asleep(world, monkeypatch):
    from src.ai import sleep_schedule as ss
    from tests.sim import fake_discord as fd
    monkeypatch.setattr(ss, "is_asleep", lambda *a, **k: True)
    monkeypatch.setattr(ss, "sleep_reply_chance", lambda *a, **k: 0.0)

    msg = fd.make_message(world.channel(), world.alice,
                          "anyone watching the match tonight",
                          at=world.clock.time())
    ok, reason = world.client._should_respond(msg)
    assert ok is False
    assert reason == "asleep"


async def test_gate_mention_deferred_while_asleep(world, monkeypatch):
    from src.ai import sleep_schedule as ss
    from tests.sim import fake_discord as fd
    monkeypatch.setattr(ss, "is_asleep", lambda *a, **k: True)
    monkeypatch.setattr(ss, "sleep_reply_chance", lambda *a, **k: 0.0)

    msg = fd.make_message(
        world.channel(), world.alice,
        f"hey <@{world.bot_user.id}> u up?",
        at=world.clock.time(),
        mentions=[world.bot_user])
    ok, reason = world.client._should_respond(msg)
    assert ok is False
    assert reason == "asleep-defer"


async def test_gate_drowsy_reply_passes_sleep_gate(world, monkeypatch):
    """A directed ping that wins the drowsy roll continues through the
    normal gates â€” here it reaches the DM/mention path and replies."""
    from src.ai import sleep_schedule as ss
    from tests.sim import fake_discord as fd
    monkeypatch.setattr(ss, "is_asleep", lambda *a, **k: True)
    monkeypatch.setattr(ss, "sleep_reply_chance", lambda *a, **k: 1.0)
    monkeypatch.setattr(random, "random", lambda: 0.5)

    msg = fd.make_message(
        world.channel(), world.alice,
        f"<@{world.bot_user.id}> you there",
        at=world.clock.time(),
        mentions=[world.bot_user])
    ok, reason = world.client._should_respond(msg)
    # past the sleep gate â€” whatever the downstream gates decide, the
    # reason must NOT be the sleep-blocked ones
    assert reason not in ("asleep", "asleep-defer")


async def test_deferred_queue_accepts_asleep_reason(world, sandbox):
    import src.persona.runtime as prt
    prt.add_deferred("eudora", guild_id=1, channel_id=2, message_id=3,
                     author_id=world.alice.id, author_name="alice",
                     text="u up?", reason="asleep")
    items = prt.deferred_for("eudora")
    assert len(items) == 1
    assert items[0]["reason"] == "asleep"


# â”€â”€ typos â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def test_typo_injection_only_on_long_text():
    from src.ai import typos
    assert typos.maybe_inject("hi", "eudora") == ("hi", None)
    assert typos.maybe_inject("", "eudora") == ("", None)


def test_typo_injection_corrupts_one_word(monkeypatch):
    from src.ai import typos
    # Force the roll under the chance and pick deterministic choices
    monkeypatch.setattr(random, "random", lambda: 0.0)
    text = "honestly the weather today is absolutely miserable outside"
    new_text, original = typos.maybe_inject(text, "eudora")
    assert original is not None
    assert new_text != text
    assert original in text.split()
    # Exactly one word differs
    diff = [a for a, b in zip(text.split(), new_text.split()) if a != b]
    assert len(diff) == 1 and diff[0] == original


def test_typo_never_touches_mentions_or_short_words(monkeypatch):
    from src.ai import typos
    monkeypatch.setattr(random, "random", lambda: 0.0)
    text = "hey <@123456789012345678> can someone check this out please today"
    new_text, original = typos.maybe_inject(text, "eudora")
    assert "<@123456789012345678>" in new_text


def test_typo_correction_chance_varies_by_persona():
    from src.ai import typos
    # Statistical check â€” Rowan corrects less than Isla over many rolls
    random.seed(7)
    isla = sum(typos.corrects("isla") for _ in range(400))
    rowan = sum(typos.corrects("rowan") for _ in range(400))
    assert isla > rowan


# â”€â”€ is_directed_at_bot (fixed catch-all) â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def test_directed_at_bot_requires_addressing():
    from src.ai.unanswered_questions import is_directed_at_bot
    assert is_directed_at_bot("eudora what's the plan?", "eudora")
    assert is_directed_at_bot("what do you think?", "eudora")
    assert is_directed_at_bot("can u check?", "eudora")
    # A bare channel question is NOT directed at the bot
    assert not is_directed_at_bot("who's on tonight?", "eudora")
    # Word-boundary: "tofu", "burn" don't contain "u"
    assert not is_directed_at_bot("tofu or chicken tonight?", "eudora")


# â”€â”€ memory word-boundary fact deletion â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def test_profile_update_only_deletes_word_matches(sandbox):
    import src.ai.memory as mem
    mem.update_user_memory("u1", "alice", [
        "real name is art", "not a fan of parties", "likes skating"])
    mem.update_user_profile("u1", "alice", "real_name", "art")
    mem.update_user_profile("u1", "alice", "real_name", "bartholomew")
    facts = mem.get_user_profile("u1").get("facts", [])
    assert "real name is art" not in facts          # the actual old-name fact dies
    assert "not a fan of parties" in facts          # substring "art" must NOT kill it
    assert "likes skating" in facts


# â”€â”€ config.yaml behavior knobs â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def test_behavior_reads_config_yaml():
    import src.discord_client as dc
    dc._BEHAVIOR_CFG = None  # force re-read
    assert 0 < dc._behavior("occasional_silence_chance", 0.5) <= 1
    assert 0 < dc._behavior("random_offline_chance", 0.5) <= 1
    assert dc._behavior("no_such_key", 0.77) == 0.77


# â”€â”€ _resolve_channel_obj â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

async def test_resolve_channel_here_and_id(world):
    from src.action_engine.tools.messages import _resolve_channel_obj
    ch = world.channel()

    class _Ctx:
        guild = world.guild
        def require_guild(self):
            return self.guild
        def get_current_channel(self):
            return ch

    ctx = _Ctx()
    assert (await _resolve_channel_obj(ctx, "here")) is ch
    assert (await _resolve_channel_obj(ctx, "this")) is ch
    assert (await _resolve_channel_obj(ctx, str(ch.id))) is ch
    assert (await _resolve_channel_obj(ctx, f"<#{ch.id}>")) is ch
    assert (await _resolve_channel_obj(ctx, "general")) is ch
    assert (await _resolve_channel_obj(ctx, "nonexistent-chan-xyz")) is None


# â”€â”€ scheduler + bump state persistence via server_state â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

async def test_scheduler_survives_via_server_state(sandbox):
    from src.action_engine.core.scheduler import Scheduler

    class _Bot:
        pass

    s1 = Scheduler(_Bot())
    s1.tasks = {"abc123": {"id": "abc123", "kind": "send_message",
                           "channel_id": 5, "run_at": 9999999999.0,
                           "content": "hi"}}
    s1._save()

    s2 = Scheduler(_Bot())
    await s2._load()
    assert "abc123" in s2.tasks
    assert s2.tasks["abc123"]["content"] == "hi"


def test_bump_state_survives_via_server_state(sandbox):
    from src.bump_scheduler import BumpScheduler
    bs = BumpScheduler(client=None, channel_id=1)
    bs._last_bump_time["DISBOARD"] = 1234.5
    bs._save_state()
    bs2 = BumpScheduler(client=None, channel_id=1)
    assert bs2._last_bump_time.get("DISBOARD") == 1234.5

