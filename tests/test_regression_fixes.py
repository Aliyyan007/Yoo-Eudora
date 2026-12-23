"""Regression tests for the deep-audit fix batch.

Each test pins a bug that was found in the codebase-wide audit and fixed:

* scheduler/prefs owner gates fail CLOSED when no owner is configured
  (empty OWNER_IDS used to silently allow everyone).
* ``stop_scheduled`` with an empty/wildcard query refuses instead of
  mass-cancelling every task (a model omitting one argument used to wipe
  the whole schedule).
* welcome system never greets while the persona is asleep — presence
  consistency (a sleeping person doesn't notice joins at 4am).
* proactive engagement sends are gated on the sleep schedule.
* ``run_text_info`` never double-runs the agent when the typing indicator
  misbehaves — a typing-teardown failure after a completed run must not
  re-execute the lookup.
* scheduler ``start()`` loads state via the non-blocking async D1 path
  (the sync wrapper froze the event loop up to 30s on a wedged network).
"""
from __future__ import annotations

import asyncio

import pytest

from tests.sim import fake_discord as fd


async def _pumped(world, coro, rounds: int = 12, step: float = 30.0):
    """Await `coro` while advancing the virtual clock — direct awaits of
    bot internals park forever on virtual sleeps otherwise (world.say does
    this for messages; tool/engagement paths need it too)."""
    task = asyncio.create_task(coro)
    for _ in range(rounds):
        if task.done():
            break
        await world.advance(step)
    if not task.done():
        task.cancel()
        raise AssertionError("pumped coroutine never completed")
    return task.result()


# ── helpers ──────────────────────────────────────────────────────────────

def _ctx(world, author, channel=None):
    """Minimal ToolContext for direct tool calls."""
    from src.action_engine.tools.context import ToolContext
    ch = channel or world.channel()
    return ToolContext(
        bot=world.client,
        guild=world.guild,
        current_channel_id=ch.id,
        author_id=author.id,
    )


# ── owner gates fail closed ─────────────────────────────────────────────

async def test_schedule_denies_everyone_when_owner_unconfigured(world, monkeypatch):
    """Empty owner config must fail CLOSED — before the fix an unset
    OWNER_IDS silently turned every user into a scheduler admin."""
    from src.action_engine.config.settings import settings
    from src.action_engine.tools.scheduler import schedule_message
    monkeypatch.setattr(settings, "owner_user_id", "")
    assert not settings.owner_ids
    out = await schedule_message(
        _ctx(world, world.alice), "here", "hi", delay_s=1)
    assert "error" in out
    assert "owner" in out["error"].lower()


async def test_schedule_denies_non_owner_and_allows_owner(world, monkeypatch):
    from src.action_engine.config.settings import settings
    from src.action_engine.tools.scheduler import schedule_message
    from src.action_engine.core import scheduler as sched_mod
    monkeypatch.setattr(settings, "owner_user_id", "12345")
    monkeypatch.setattr(
        type(settings), "is_owner", lambda self, uid: int(uid) == 12345)

    class _FakeSched:
        def __init__(self):
            self.tasks = {}

        def add(self, t):
            t.setdefault("id", "tid1")
            self.tasks[t["id"]] = t
            return t["id"]

    fake = _FakeSched()
    monkeypatch.setattr(sched_mod, "scheduler", fake)
    try:
        # non-owner (999) denied even though the channel resolves
        alice = world.alice
        out = await schedule_message(
            _ctx(world, alice), "here", "hi", delay_s=1)
        assert "error" in out
        assert not fake.tasks

        # owner passes the gate and the task is registered
        boss = world.person("boss", user_id=12345)
        out = await schedule_message(
            _ctx(world, boss), "here", "hi", delay_s=1)
        assert out.get("ok") is True
        assert len(fake.tasks) == 1
    finally:
        monkeypatch.setattr(sched_mod, "scheduler", None)


async def test_prefs_tools_fail_closed_without_owner(world, monkeypatch):
    from src.action_engine.config.settings import settings
    from src.action_engine.tools.prefs import (
        delete_preference, get_preferences, set_preference)
    monkeypatch.setattr(settings, "owner_user_id", "")
    ctx = _ctx(world, world.alice)
    for coro in (
        set_preference(ctx, "k", "v"),
        get_preferences(ctx),
        delete_preference(ctx, "k"),
    ):
        out = await coro
        assert "error" in out and "owner" in out["error"].lower()


# ── stop_scheduled empty-query refusal ───────────────────────────────────

async def test_stop_scheduled_empty_query_refuses_mass_cancel(world, monkeypatch):
    """A model omitting the query argument must never wipe every task —
    the old empty-query behaviour cancelled ALL scheduled work."""
    from src.action_engine.config.settings import settings
    from src.action_engine.tools.scheduler import stop_scheduled
    from src.action_engine.core import scheduler as sched_mod
    monkeypatch.setattr(settings, "owner_user_id", "12345")
    monkeypatch.setattr(
        type(settings), "is_owner", lambda self, uid: int(uid) == 12345)

    class _FakeSched:
        def __init__(self):
            self.tasks = {
                "aaaa1111": {"id": "aaaa1111", "label": "morning ping",
                             "channel_name": "general", "content": "gm",
                             "run_at": 0, "interval_s": 60},
                "bbbb2222": {"id": "bbbb2222", "label": "night ping",
                             "channel_name": "general", "content": "gn",
                             "run_at": 0, "interval_s": 60},
            }

        def list(self):
            return list(self.tasks.values())

        def cancel(self, pred):
            killed = [t for t in self.tasks.values() if pred(t)]
            for t in killed:
                del self.tasks[t["id"]]
            return killed

    fake = _FakeSched()
    monkeypatch.setattr(sched_mod, "scheduler", fake)
    try:
        boss = world.person("boss", user_id=12345)
        ctx = _ctx(world, boss)

        for empty in ("", "   ", None):
            out = await stop_scheduled(ctx, empty)
            assert out.get("ok") is not True
            assert "error" in out
            assert len(fake.tasks) == 2, \
                f"empty query {empty!r} cancelled tasks"
            # the refusal lists current tasks so the model/user can pick
            assert out.get("tasks"), "refusal should list active tasks"

        # a real query still cancels exactly the match
        out = await stop_scheduled(ctx, "morning")
        assert out.get("ok") is True
        assert len(fake.tasks) == 1
        assert "bbbb2222" in fake.tasks
    finally:
        monkeypatch.setattr(sched_mod, "scheduler", None)


# ── welcome sleep gate ───────────────────────────────────────────────────

async def test_welcome_never_greets_while_asleep(world, monkeypatch):
    """Presence consistency: a persona that's asleep (idle/invisible) must
    not instantly notice a join and greet at 4am."""
    from src.ai import sleep_schedule
    from src.ai.welcome_system import WelcomeSystem
    # welcome_system imports sleep_schedule function-locally, so patching
    # the canonical module attribute covers every use site.
    monkeypatch.setattr(sleep_schedule, "is_asleep", lambda *a, **k: True)

    ws = WelcomeSystem()
    newcomer = world.person("newbie")
    ch = world.channel()
    before = len(ch.sent_log)
    await _pumped(world, ws.handle_new_member(newcomer, world.client))
    assert len(ch.sent_log) == before, \
        "greeted a new member while the persona was asleep"


async def test_welcome_greets_when_awake(world, monkeypatch):
    """Control: the same path DOES greet when awake (so the sleep test
    above isn't vacuous)."""
    from src.ai import sleep_schedule
    from src.ai.welcome_system import WelcomeSystem
    monkeypatch.setattr(sleep_schedule, "is_asleep", lambda *a, **k: False)
    # deterministic: never randomly skip
    monkeypatch.setenv("WELCOME_SKIP_CHANCE", "0")

    ws = WelcomeSystem()
    newcomer = world.person("newbie2")
    await _pumped(world, ws.handle_new_member(newcomer, world.client))
    sent = world.sent()
    assert any(newcomer.display_name.split()[0].lower() in s.lower()
               or "welcome" in s.lower() for s in sent), \
        f"no greeting sent while awake: {sent}"


# ── proactive engagement sleep gate ──────────────────────────────────────

async def test_engagement_send_skipped_while_asleep(world, monkeypatch):
    """The shared proactive-send pipeline must refuse to fire while the
    persona sleeps — a spontaneous ping at 4am is a bot tell."""
    from src.ai import sleep_schedule
    from src.proactive_messaging import ProactiveMessenger
    monkeypatch.setattr(sleep_schedule, "is_asleep", lambda *a, **k: True)

    pm = ProactiveMessenger(world.client, set())
    ch = world.channel()
    before = len(ch.sent_log)
    out = await pm._send_engagement(ch, "revive", "hello anyone here?")
    assert out is None
    assert len(ch.sent_log) == before


async def test_engagement_send_fires_when_awake(world, monkeypatch):
    """Control: awake persona's engagement send completes the pipeline."""
    from src.ai import sleep_schedule
    from src.proactive_messaging import ProactiveMessenger
    monkeypatch.setattr(sleep_schedule, "is_asleep", lambda *a, **k: False)

    pm = ProactiveMessenger(world.client, set())
    ch = world.channel()
    task_out = await _pumped(
        world, pm._send_engagement(ch, "revive", "hello anyone here?"))
    assert task_out is not None
    contents = [m.get("content", "") for m in ch.sent_log]
    assert "hello anyone here?" in contents, f"nothing sent: {contents}"


# ── run_text_info never double-runs ──────────────────────────────────────

async def test_info_lookup_not_doubled_when_teardown_hiccups(world):
    """If the typing context manager misbehaves AFTER the agent already
    ran, the lookup must not execute a second time — before the fix any
    exception in the block triggered a full re-run (double tool execution,
    double LLM cost)."""
    from src.ai.action_bridge import get_action_worker
    w = get_action_worker(world.client)
    await w._ensure_ready()

    runs = []
    orig_run = w._run_agent

    async def _counting_run(*a, **k):
        runs.append(1)
        return await orig_run(*a, **k)

    w._run_agent = _counting_run

    class _BadTyping:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            raise RuntimeError("typing teardown exploded")

    ch = world.channel()
    monkey_typing = lambda: _BadTyping()
    orig_typing = ch.typing
    ch.typing = monkey_typing
    try:
        world.llm.agent_planner = None
        msg = fd.make_message(
            ch, world.alice, "who is the newest member",
            at=world.clock.time())
        await w.run_text_info(msg, "who is the newest member")
    finally:
        ch.typing = orig_typing
        w._run_agent = orig_run
    assert len(runs) == 1, f"agent ran {len(runs)}x — double execution"


async def test_info_lookup_falls_back_when_typing_cannot_start(world):
    """The legitimate retry: typing never even started (stale channel
    post-rotation) — the lookup runs exactly once, bare."""
    from src.ai.action_bridge import get_action_worker
    w = get_action_worker(world.client)
    await w._ensure_ready()

    runs = []
    orig_run = w._run_agent

    async def _counting_run(*a, **k):
        runs.append(1)
        return await orig_run(*a, **k)

    w._run_agent = _counting_run

    def _exploding_typing():
        raise RuntimeError("channel is gone")

    ch = world.channel()
    orig_typing = ch.typing
    ch.typing = _exploding_typing
    try:
        msg = fd.make_message(
            ch, world.alice, "who is the newest member",
            at=world.clock.time())
        await w.run_text_info(msg, "who is the newest member")
    finally:
        ch.typing = orig_typing
        w._run_agent = orig_run
    assert len(runs) == 1, f"agent ran {len(runs)}x"


# ── rotation live-client rebind ──────────────────────────────────────────

async def test_ctx_live_bot_rebinds_after_rotation(world):
    """Deferred work (auto-bump timers, scheduled jobs) captures a ctx at
    request time. Before the fix it fired on the dying persona's closed
    connection after rotation — the bot silently stopped bumping. The ctx
    must resolve the CURRENT live client through the supervisor registry."""
    from src.ai.action_bridge import get_action_worker
    from src.persona import manager as pm
    w = get_action_worker(world.client)
    await w._ensure_ready()
    ch = world.channel()
    ctx = w._ctx_for(ch, world.alice.id)

    # No rotation state published → falls back to the bound client
    assert ctx.get_live_bot() is world.client

    # Rotation: a NEW client is now live — the SAME ctx must rebind
    sentinel = object()
    pm._set_live_client(sentinel)
    try:
        assert ctx.get_live_bot() is sentinel
    finally:
        pm._set_live_client(None)
    # cleared again (offline gap) → back to the bound client
    assert ctx.get_live_bot() is world.client


# ── scheduler non-blocking load ──────────────────────────────────────────

async def test_scheduler_load_uses_async_d1_path(world, monkeypatch):
    """start() must not call the synchronous D1 wrapper (it blocks the
    event loop up to 30s). The async variant is the only allowed path."""
    import src.action_engine.core.scheduler as sched_mod

    calls = {"sync": 0, "async": 0}

    def _sync_blocker(key):
        calls["sync"] += 1
        return None

    async def _async_loader(key):
        calls["async"] += 1
        return None

    monkeypatch.setattr("src.ai.d1_memory.load_server_state", _sync_blocker)
    monkeypatch.setattr("src.ai.d1_memory.load_server_state_async", _async_loader)

    s = sched_mod.Scheduler(world.client)
    await s.start()
    try:
        assert calls["sync"] == 0, "start() used the blocking sync D1 wrapper"
        assert calls["async"] == 1
    finally:
        await s.stop()
