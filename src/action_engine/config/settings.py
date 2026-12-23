"""Central typed configuration loader.

Reads the `.env` file once at import time and exposes a validated
`settings` singleton. All Groq keys (`GROQ_API_KEY`, `GROQ_API_KEY_2`, ...)
are auto-discovered from the raw environment so you can add as many as you
like without touching this file.
"""
from __future__ import annotations

import os
import re
import json
from pathlib import Path
from typing import List
from typing_extensions import Annotated

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict, NoDecode

# .env lives at <repo>/config/.env — the same file src/main.py and
# src/ai/llm.py already load into os.environ at startup. We do NOT call
# load_dotenv() ourselves: pydantic reads the file via `env_file` for its
# own fields, and re-injecting the file's vars into os.environ here would
# leak real credentials into test runs that deliberately strip them.
_PROJECT_ROOT = Path(__file__).resolve().parents[3]
_ENV_PATH = _PROJECT_ROOT / "config" / ".env"
# The host process already loads config/.env before importing the action
# engine. Reading it again here makes test isolation impossible (scrubbing
# os.environ would still hydrate real secrets). Opt in only for standalone
# engine use.
_ACTION_ENV_FILE = str(_ENV_PATH) if os.getenv("ACTION_ENGINE_LOAD_ENV_FILE") == "1" else None


def _collect_groq_keys() -> List[str]:
    """Discover every GROQ_API_KEY[_N] env var, preserving order."""
    keys: list[str] = []
    seen: set[str] = set()
    # Match GROQ_API_KEY, GROQ_API_KEY_2, GROQ_API_KEY_10, ...
    pattern = re.compile(r"^GROQ_API_KEY(?:_(\d+))?$")
    items: list[tuple[int, str]] = []
    for name, value in os.environ.items():
        m = pattern.match(name)
        if not m:
            continue
        v = (value or "").strip()
        if not v or v in seen:
            continue
        seen.add(v)
        # bare GROQ_API_KEY sorts as index 1
        idx = int(m.group(1)) if m.group(1) else 1
        items.append((idx, v))
    items.sort(key=lambda t: t[0])
    keys = [v for _, v in items]
    return keys


class Settings(BaseSettings):
    """Validated, typed settings for the whole bot."""

    model_config = SettingsConfigDict(
        env_file=_ACTION_ENV_FILE,
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",
    )

    # --- Discord ---
    # Optional and currently unused inside the action engine: host startup
    # supports persona-only token layouts (DISCORD_TOKEN_ISLA/ROWAN without a
    # legacy DISCORD_TOKEN), and requiring this here silently disabled every
    # action capability in that valid configuration.
    # Secrets are repr=False — pytest tracebacks and debug logs print full
    # model reprs, and a crash report must never carry live tokens/keys.
    discord_token: str = Field("", alias="DISCORD_TOKEN", repr=False)

    # Comma-separated list of owner IDs — "123" or "123,456" both work.
    owner_user_id: str = Field("0", alias="OWNER_USER_ID")
    command_channel_id: int = Field(0, alias="COMMAND_CHANNEL_ID")

    @property
    def owner_ids(self) -> frozenset[int]:
        """All owner IDs — comma/semicolon separated in .env."""
        out = set()
        for p in str(self.owner_user_id or "").replace(";", ",").split(","):
            p = p.strip()
            if p.isdigit():
                out.add(int(p))
        return frozenset(out)

    def is_owner(self, uid: int) -> bool:
        """Unified owner check — engine env ids PLUS the host owner_system
        registry (its hardcoded + OWNER_IDS ids). Two divergent lists meant
        a hardcoded owner could command the conversation engine but got
        denied by every tool gate."""
        try:
            if int(uid) in self.owner_ids:
                return True
        except (TypeError, ValueError):
            pass
        try:
            from src.ai.owner_system import is_owner as _host_is_owner
            return _host_is_owner(str(uid))
        except Exception:
            return False

    # --- Groq ---
    groq_model_text: str = Field("openai/gpt-oss-120b", alias="GROQ_MODEL_TEXT")
    groq_model_chat: str = Field("openai/gpt-oss-20b", alias="GROQ_MODEL_CHAT")
    # ROUTER_MODEL: the cheap arbiter classifying ACTION vs CHAT.
    # llama-3.3-70b-versatile was retired on Groq's free tier (every call
    # 404'd → silent CHAT fallback); gpt-oss-20b is the live cheap default —
    # the same model config.yaml uses for intent detection.
    router_model: str = Field(
        "openai/gpt-oss-20b", alias="ROUTER_MODEL")
    groq_model_vision: str = Field(
        "meta-llama/llama-4-scout-17b-16e-instruct", alias="GROQ_MODEL_VISION"
    )
    groq_request_timeout_s: float = Field(45.0, alias="GROQ_REQUEST_TIMEOUT_S")

    # --- Klipy ---
    klipy_api_key: str = Field("", alias="KLIPY_API_KEY", repr=False)

    # --- Behaviour ---
    message_history_limit: int = Field(20, alias="MESSAGE_HISTORY_LIMIT")
    max_tool_rounds: int = Field(8, alias="MAX_TOOL_ROUNDS")
    log_level: str = Field("INFO", alias="LOG_LEVEL")

    # --- Auto-bump ---
    bump_channel_ids: Annotated[list[int], NoDecode] = Field(default_factory=list, alias="BUMP_CHANNEL_IDS")
    auto_bump: bool = Field(False, alias="AUTO_BUMP")

    # --- Voice chat ---
    voice_enabled: bool = Field(True, alias="VOICE_ENABLED")
    voice_stt_model: str = Field("whisper-large-v3-turbo", alias="VOICE_STT_MODEL")
    fish_api_key: str = Field("", alias="FISH_API_KEY", repr=False)
    fish_voice_id: str = Field("", alias="FISH_VOICE_ID")
    fish_model: str = Field("s2.1-pro-free", alias="FISH_MODEL")
    # Behaviour timing
    voice_idle_ask_minutes: float = Field(12.0, alias="VOICE_IDLE_ASK_MINUTES")
    voice_alone_seconds: float = Field(75.0, alias="VOICE_ALONE_SECONDS")
    voice_greet_on_join: bool = Field(True, alias="VOICE_GREET_ON_JOIN")
    voice_auto_join: bool = Field(True, alias="VOICE_AUTO_JOIN")
    # smart-turn ONNX endpointing — on tiny hosts (Render free 512MB) the
    # transformers+onnxruntime footprint can OOM; set false to use the
    # regex fallback
    voice_smart_turn: bool = Field(True, alias="VOICE_SMART_TURN")

    # --- Derived (not from env directly) ---
    groq_keys: List[str] = Field(default_factory=list, repr=False)

    @field_validator("command_channel_id", mode="before")
    @classmethod
    def _empty_to_zero(cls, v):
        if v in (None, "", "None"):
            return 0
        return int(v)

    @field_validator("bump_channel_ids", mode="before")
    @classmethod
    def _parse_bump_channels(cls, v):
        """Parse BUMP_CHANNEL_IDS from comma-separated string or list."""
        if v is None or v == "" or v == []:
            return []
        if isinstance(v, (list, tuple)):
            return [int(x) for x in v]
        if isinstance(v, str):
            # Handle comma-separated or JSON array format.
            s = v.strip()
            if s.startswith("["):
                try:
                    arr = json.loads(s)
                    if isinstance(arr, list):
                        return [int(x) for x in arr]
                except Exception:
                    pass
            parts = [p.strip().strip('"\'') for p in s.strip("[]").split(",") if p.strip()]
            return [int(p) for p in parts]
        if isinstance(v, int):
            return [v]
        return []

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # Host/env conventions historically used OWNER_IDS or OWNER_ID while
        # this engine's original field was OWNER_USER_ID. Accept all three;
        # OWNER_USER_ID remains the most specific/explicit setting.
        if str(self.owner_user_id or "").strip() in ("", "0"):
            fallback = os.getenv("OWNER_IDS") or os.getenv("OWNER_ID")
            if fallback:
                self.owner_user_id = fallback
        # Host convention is singular BUMP_CHANNEL_ID; this engine's field
        # is plural. Without the fallback the bump-channel filter silently
        # disabled itself on every deployment that set the documented var.
        if not self.bump_channel_ids:
            single = (os.getenv("BUMP_CHANNEL_ID") or "").strip()
            if single.isdigit():
                self.bump_channel_ids = [int(single)]
        # Same mismatch for Fish Audio — render.yaml/.env declare
        # FISH_AUDIO_*; accept them as fallbacks.
        if not self.fish_api_key:
            self.fish_api_key = os.getenv("FISH_AUDIO_API_KEY", "")
        if not self.fish_voice_id:
            self.fish_voice_id = os.getenv("FISH_AUDIO_VOICE_ID", "")
        if not self.fish_model:
            self.fish_model = os.getenv("FISH_AUDIO_MODEL", "s2.1-pro-free")
        # Populate groq_keys from the raw env (not model fields).
        if not self.groq_keys:
            self.groq_keys = _collect_groq_keys()

    @property
    def project_root(self) -> Path:
        return _PROJECT_ROOT

    @property
    def logs_dir(self) -> Path:
        d = _PROJECT_ROOT / "logs"
        d.mkdir(exist_ok=True)
        return d

    @property
    def data_dir(self) -> Path:
        d = _PROJECT_ROOT / "data"
        d.mkdir(exist_ok=True)
        return d


settings = Settings()
