"""Pytest sandbox for the AI persona simulation suite.

Guarantees:
* no real network — Groq/Discord/D1 are faked or disabled
* no real state — every module writing to data/ is pointed at a tmp dir
* no real secrets — env vars are scrubbed before any src module loads
* deterministic randomness — tests can seed random
"""
from __future__ import annotations

import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

# ── Scrub dangerous env BEFORE src imports ────────────────────────────────────
# config/.env holds REAL tokens — llm.py / d1_client load it at import time.
# Stop src loaders re-injecting real secrets into the test process behind
# the scrub's back (llm.py load_dotenv / d1_client file fallback).
os.environ["EUDORA_NO_ENV_FILE"] = "1"
os.environ["GROQ_API_KEY"] = "fake-key-for-tests"
for _i in range(2, 20):
    os.environ.pop(f"GROQ_API_KEY_{_i}", None)
os.environ.pop("DISCORD_TOKEN", None)
os.environ.pop("DISCORD_TOKEN_ISLA", None)
os.environ.pop("DISCORD_TOKEN_ROWAN", None)
os.environ.pop("FISH_AUDIO_API_KEY", None)
os.environ.pop("CF_D1_ACCOUNT_ID", None)
os.environ.pop("CF_D1_DATABASE_ID", None)
os.environ.pop("CF_D1_API_TOKEN", None)
os.environ["TEXT_CHANNEL_IDS"] = "111111111"
os.environ["ACTION_WORKER_ENABLED"] = os.environ.get("ACTION_WORKER_ENABLED", "1")
os.environ["OWNER_IDS"] = "999000999"


@pytest.fixture()
def sandbox(tmp_path, monkeypatch):
    """Redirect every persistent-state path into a tmp dir.

    Covers BOTH path styles in the codebase: cwd-relative "data/..." and
    repo-root-anchored constants (memory.py, persona/runtime.py).
    """
    monkeypatch.chdir(tmp_path)
    data_dir = tmp_path / "data"
    data_dir.mkdir(exist_ok=True)

    # Repo-anchored constants
    import src.ai.memory as mem_mod
    monkeypatch.setattr(mem_mod, "_MEMORY_FILE", str(data_dir / "memory.json"))

    import src.persona.runtime as prt
    monkeypatch.setattr(prt, "_DATA_DIR", str(data_dir))
    monkeypatch.setattr(prt, "_REGISTRY_FILE", str(data_dir / "persona_registry.json"))
    monkeypatch.setattr(prt, "_STATE_FILE", str(data_dir / "persona_state.json"))
    monkeypatch.setattr(prt, "_PENDING_DIR", str(data_dir / "pending"))
    monkeypatch.setattr(prt, "_DEFERRED_DIR", str(data_dir / "deferred"))

    import src.ai.llm as llm_mod
    monkeypatch.setattr(llm_mod, "_COOLDOWN_FILE", str(data_dir / "groq_cooldowns.json"))

    # Repo-anchored action-engine/bump stores — chdir alone doesn't cover
    # these (Path(__file__)-relative), so tasks/prefs/bump cooldowns would
    # leak between tests AND into a live install's data/.
    import src.action_engine.core.scheduler as sched_mod
    monkeypatch.setattr(sched_mod, "STORE", data_dir / "scheduled_tasks.json")

    import src.action_engine.tools.prefs as prefs_mod
    monkeypatch.setattr(prefs_mod, "STORE", data_dir / "prefs.json")

    import src.bump_scheduler as bump_mod
    monkeypatch.setattr(bump_mod.BumpScheduler, "_STATE_FILE",
                        str(data_dir / "bump_state.json"))

    # D1 must stay unreachable — force JSON fallback
    import src.ai.d1_client as d1c
    monkeypatch.setattr(d1c, "_ACCOUNT_ID", "")
    monkeypatch.setattr(d1c, "_DATABASE_ID", "")
    monkeypatch.setattr(d1c, "_API_TOKEN", "")
    try:
        import src.ai.d1_memory as d1m
        if hasattr(d1m, "_d1_available"):
            monkeypatch.setattr(d1m, "_d1_available", lambda: False)
    except Exception:
        pass

    # Web search (DuckDuckGo) must never hit the network
    import src.ai.search as search_mod
    monkeypatch.setattr(search_mod, "search", lambda q: "")

    # Ambient-realism rolls are seeded randomness — a 15% occasional-silence
    # or 2% random-offline flip turns "did it reply?" assertions into flakes.
    # Tests exercising the feature re-patch _BEHAVIOR_CFG themselves.
    import src.discord_client as dc
    _cfg = dict(dc._BEHAVIOR_CFG or {})
    _cfg["occasional_silence_chance"] = 0.0
    _cfg["random_offline_chance"] = 0.0
    monkeypatch.setattr(dc, "_BEHAVIOR_CFG", _cfg)

    return tmp_path


@pytest.fixture()
async def world(sandbox):
    """A fresh simulated Discord server + wired client per test."""
    from tests.sim.world import SimWorld
    w = await SimWorld.build()
    yield w
    await w.teardown()
