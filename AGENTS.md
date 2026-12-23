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
