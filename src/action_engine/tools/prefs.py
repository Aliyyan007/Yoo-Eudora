"""Owner preferences — standing settings the owner sets once and the bot
honours forever (persists across restarts).

Examples: "always greet new members in #general", "prefer the main chat
for announcements". Stored flat in data/prefs.json — the event layer reads
them to steer behaviour (see core/events.py welcome_channel usage).
"""
from __future__ import annotations

import json
from pathlib import Path

from src.action_engine.config.settings import settings
from src.action_engine.tools.context import ToolContext

STORE = Path(__file__).resolve().parents[3] / "data" / "prefs.json"
_STATE_KEY = "prefs"


def _load() -> dict:
    """D1 server_state is primary (file dies on Render's ephemeral FS);
    the file is a one-time migration source + JSON fallback."""
    try:
        from src.ai.d1_memory import load_server_state
        state = load_server_state(_STATE_KEY)
        if isinstance(state, dict) and isinstance(state.get("prefs"), dict):
            return state["prefs"]
    except Exception:  # noqa: BLE001
        pass
    try:
        return json.loads(STORE.read_text())
    except Exception:  # noqa: BLE001
        return {}


def _save(p: dict) -> None:
    """Atomic write — tmp file + replace, plus D1 server_state so prefs
    survive container rebuilds."""
    try:
        from src.ai.d1_memory import save_server_state
        save_server_state(_STATE_KEY, {"prefs": p})
    except Exception:  # noqa: BLE001
        pass
    try:
        STORE.parent.mkdir(parents=True, exist_ok=True)
        tmp = STORE.with_suffix(".tmp")
        tmp.write_text(json.dumps(p, indent=1))
        tmp.replace(STORE)
    except Exception:  # noqa: BLE001
        pass


def get_pref(key: str, default=None):
    """Read a preference — used by event handlers/tools."""
    return _load().get(key, default)


async def set_preference(ctx: ToolContext, key: str, value: str) -> dict:
    """Store an owner preference, e.g. key=welcome_channel value=general.
    Owner-only."""
    if settings.owner_ids and not settings.is_owner(ctx.author_id):
        return {"error": "Only the owner can set preferences."}
    p = _load()
    p[key.strip().lower().replace(" ", "_")] = value.strip()
    _save(p)
    return {"ok": True, "set": {key: value},
            "note": "I'll use this from now on."}


async def get_preferences(ctx: ToolContext) -> dict:
    """List all stored owner preferences."""
    if settings.owner_ids and not settings.is_owner(ctx.author_id):
        return {"error": "Only the owner can view preferences."}
    return {"preferences": _load()}


async def delete_preference(ctx: ToolContext, key: str) -> dict:
    """Remove a stored preference. Owner-only."""
    if settings.owner_ids and not settings.is_owner(ctx.author_id):
        return {"error": "Only the owner can delete preferences."}
    p = _load()
    # Keys are normalized on write (lower + underscores) — look up the same
    # way or "welcome channel" can be set but never deleted.
    k = key.strip().lower().replace(" ", "_")
    if k not in p:
        return {"error": f"No preference '{key}'.", "keys": list(p)}
    del p[k]
    _save(p)
    return {"ok": True, "deleted": key}
