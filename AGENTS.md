# Agent Notes — Yoo-Eudora

## Verification

- Full suite: `python -m pytest tests/ -o addopts="" -q` (~15 min, 400+ tests).
  `pytest.ini` forces `-x` in addopts — `-o addopts=""` is required to see
  ALL failures in one run instead of stopping at the first.
- Fast focused loop: `python -m pytest tests/test_actions_matrix.py -q`
  (~21s, exercises the whole action engine end-to-end in the sim).
- Everything is fake in tests: no network, no Discord, no Groq, no D1.
  If a test needs the network something is wrong with the harness, not the test.

## Test harness invariants (do not break these)

- `tests/conftest.py` scrubs real secrets BEFORE src imports and sets
  `EUDORA_NO_ENV_FILE=1` — src loaders (llm.py, d1_client) must keep
  honoring that flag or real tokens hydrate into the test process.
- `tests/sim/world.py` pins the personas' UK wall-clock to mid-afternoon.
  Without this the entire suite is time-of-day flaky (run at night →
  everyone asleep → mass failures). Sleep behavior tests monkeypatch
  `sleep_schedule` explicitly.
- The virtual clock patches `time.time`/`asyncio.sleep`. Production code
  that awaits bot internals directly in tests must pump the clock
  (see `world.say` or `_pumped` in tests/test_regression_fixes.py).
- Never use `asyncio.to_thread`/`run_in_executor` for mandatory startup
  work on the event loop — the thread hop is real-time and outruns the
  virtual clock. Use the native async D1 variants
  (`load_server_state_async`/`save_server_state_async`) instead of the
  blocking sync wrappers.
- Engine `settings` keeps secrets `repr=False` — pytest prints model
  reprs in tracebacks.

## Production pitfalls already burned once

- Persona rotation closes the discord client. Anything capturing the
  client long-term (deferred timers, scheduled jobs, tool contexts) must
  resolve through `ToolContext.bot_getter` / `persona.manager.get_live_client()`
  or it silently dies on the first rotation.
- Groq rate limits are per key+model — cool keys per model, not globally.
- The sync `load_server_state`/`save_server_state` wrappers block up to
  30s on a wedged network — never call them on the event loop.
- `data/` in the repo IS the live install's state. Tests must stay
  sandboxed; a leak shows up as phantom scheduled tasks firing in prod.
- Rotations don't respect bedtime — a persona routinely rotates in asleep.
  Any retry window/deadline in proactive systems must count AWAKE time,
  never wall-clock, or it expires while the persona is unconscious
  (this killed the arrival beat the first morning in production).
- Every proactive mechanism except the spontaneous fallback keys on
  recent human activity (revive: silence < 4h, arrival: humans within
  3.5h, auto-chat: 30min, scan: 2h). Without the fallback a server quiet
  for 4h locks the bot out completely — 14h of silence in production.
  Do not add activity requirements to the proactive loop's home-channel
  fallback; the shared engagement gate is the only frequency limiter.

## Addressee resolution (src/ai/addressee.py)

Open messages are NOT automatically for the bot. The structural tracker
(pair-completion, vocative-binding, dyad-alternation) decides who a
message is really for before `_should_respond` rolls any dice:

- The tracker is a process-wide singleton — tests must reset it
  (SimWorld.build does) or dyads leak across tests.
- It must see EVERY message including the bot's own, or the structure is
  wrong. Bot turns are excluded from dyad detection so a bot interjection
  can't dissolve the dyad and license the next one.
- resolve() needs `exclude_mid` = the message being judged: messages are
  logged before the funnel runs, and a message must never count as its
  own prior context (every pair would look instantly closed).
- self.user.id must always be in bot_ids even before the persona registry
  publishes — otherwise mentions of the bot read as foreign vocatives.
- High-confidence foreign messages never reach the funnel's random rolls.
  Medium ones are damped ×0.15 — humans occasionally join dyads, they just
  don't answer questions meant for someone else.
- Questions inside foreign threads are also excluded from the
  unanswered-questions tracker — otherwise they resurface through the
  back door on the next mention.
