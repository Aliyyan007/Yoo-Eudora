"""GroqPool unit tests — key rotation, per-model cooldowns, auth parking,
request timeouts, and the vision-404 latch.

The pool is the bot's most important reliability component: every reply,
classification, vision describe, and tool decision flows through it. These
tests use fake per-key clients — no network, no real keys.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import httpx
import pytest
from groq import AuthenticationError as GroqAuthenticationError
from groq import NotFoundError as GroqNotFoundError
from groq import RateLimitError as GroqRateLimitError

from src.action_engine.core.groq_pool import GroqPool


# ── fakes ────────────────────────────────────────────────────────────────

def _http_error(status: int):
    req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    return httpx.Response(status, request=req)


def _rate_limit_error():
    return GroqRateLimitError("rate limited", response=_http_error(429), body=None)


def _auth_error():
    return GroqAuthenticationError("bad key", response=_http_error(401), body=None)


def _not_found_error():
    return GroqNotFoundError("model_not_found", response=_http_error(404), body=None)


def _chat_response(content: str = "ok"):
    msg = SimpleNamespace(content=content, tool_calls=None)
    return SimpleNamespace(choices=[SimpleNamespace(message=msg)])


class FakeClient:
    """AsyncGroq-shaped fake. `handler(kwargs)` returns a response or raises."""

    def __init__(self, handler):
        self.calls: list[dict] = []
        self._handler = handler

        async def _create(**kw):
            self.calls.append(kw)
            out = self._handler(kw)
            if isinstance(out, Exception):
                raise out
            return out

        self.chat = SimpleNamespace(
            completions=SimpleNamespace(create=_create))


def _pool_with(keys_behaviors: dict, monkeypatch=None) -> GroqPool:
    """A pool whose per-key clients are replaced by fakes.

    keys_behaviors: {key: handler} in insertion order."""
    pool = GroqPool(keys=list(keys_behaviors))
    for st in pool._states:
        st.client = FakeClient(keys_behaviors[st.key])
    return pool


@pytest.fixture()
def fast_sleep(monkeypatch):
    """Backoff sleeps must not cost real seconds in unit tests."""
    real_sleep = asyncio.sleep

    async def _fast(d):
        await real_sleep(0)

    monkeypatch.setattr(asyncio, "sleep", _fast)


# ── rotation ─────────────────────────────────────────────────────────────

async def test_round_robin_alternates_keys():
    hits = []

    def _ok(tag):
        def handler(kw):
            hits.append(tag)
            return _chat_response(tag)
        return handler

    pool = _pool_with({"k1": _ok("k1"), "k2": _ok("k2")})
    await pool.chat(model="m", messages=[])
    await pool.chat(model="m", messages=[])
    assert hits == ["k1", "k2"], "round-robin must spread load across keys"


async def test_success_resets_error_counter():
    pool = _pool_with({"k1": lambda kw: _chat_response(), "k2": lambda kw: _chat_response()})
    st = pool._states[0]
    st.errors = 5
    await pool.chat(model="m", messages=[])
    assert st.errors == 0


# ── per-model cooldown granularity ───────────────────────────────────────

async def test_rate_limit_cools_only_the_limited_model(fast_sleep):
    """A 429 on the big model must not idle the key for the cheap model —
    Groq quota is per key+model, and treating it as account-wide used to
    waste half the fleet's capacity during 120b cooldowns."""
    state = {"k1_calls": 0}

    def k1_handler(kw):
        state["k1_calls"] += 1
        if kw["model"] == "big":
            return _rate_limit_error()
        return _chat_response("from-k1")

    pool = _pool_with({
        "k1": k1_handler,
        "k2": lambda kw: _chat_response("from-k2"),
    })

    resp = await pool.chat(model="big", messages=[])
    assert resp.choices[0].message.content == "from-k2", \
        "429 on k1 must fail over to k2"
    # k1 is cooling on 'big' — verify the granularity directly
    st1 = pool._states[0]
    assert st1.unavailable_until("big") > 0
    assert st1.unavailable_until("small") == 0.0, \
        "the cheap model must remain available on the same key"
    assert pool._next_ready("small") is not None


async def test_account_wide_auth_parking_beats_per_model(fast_sleep):
    """Auth failures are key-wide (unlike quota): the bad key parks for
    every model, not just the one that failed."""
    def k1_handler(kw):
        return _auth_error()

    pool = _pool_with({
        "k1": k1_handler,
        "k2": lambda kw: _chat_response("from-k2"),
    })
    resp = await pool.chat(model="big", messages=[])
    assert resp.choices[0].message.content == "from-k2"
    st1 = pool._states[0]
    assert st1.cooling_until > 0, "auth failure must park the whole key"
    assert st1.unavailable_until("any-model") > 0


async def test_expired_model_cooldown_entries_pruned():
    pool = _pool_with({"k1": lambda kw: _chat_response(), "k2": lambda kw: _chat_response()})
    st = pool._states[0]
    st.model_cooling_until["old-model"] = -1.0  # long expired
    pool._next_ready("m")
    assert "old-model" not in st.model_cooling_until


# ── error handling ───────────────────────────────────────────────────────

async def test_bad_request_fails_fast_without_rotation():
    """400s are deterministic — rotating keys can't fix malformed payloads,
    so the other key must not even be tried."""
    calls = {"k1": 0, "k2": 0}

    def h(tag):
        def handler(kw):
            calls[tag] += 1
            from groq import BadRequestError
            return BadRequestError("bad", response=_http_error(400), body=None)
        return handler

    pool = _pool_with({"k1": h("k1"), "k2": h("k2")})
    from groq import BadRequestError
    with pytest.raises(BadRequestError):
        await pool.chat(model="m", messages=[], max_retries=3)
    assert calls["k1"] == 1 and calls["k2"] == 0


async def test_all_keys_rate_limited_raises_after_retries(fast_sleep):
    pool = _pool_with({
        "k1": lambda kw: _rate_limit_error(),
        "k2": lambda kw: _rate_limit_error(),
    })
    with pytest.raises(RuntimeError, match="failed after"):
        await pool.chat(model="m", messages=[], max_retries=2)


# ── request timeout ──────────────────────────────────────────────────────

async def test_slow_key_is_bounded_by_timeout(fast_sleep, monkeypatch):
    """A hung HTTPS request must not hold a reply hostage forever — the
    per-request timeout fails over to the next key."""
    from src.action_engine.config.settings import settings
    monkeypatch.setattr(settings, "groq_request_timeout_s", 0.05)

    async def _never():
        await asyncio.get_running_loop().create_future()

    def k1_handler(kw):
        # not raised — the create() coroutine itself hangs
        return _chat_response()

    pool = _pool_with({
        "k1": k1_handler,
        "k2": lambda kw: _chat_response("fast"),
    })

    # replace k1's create with a genuinely hanging coroutine
    async def _hanging(**kw):
        await asyncio.get_running_loop().create_future()

    pool._states[0].client.chat.completions.create = _hanging
    resp = await pool.chat(model="m", messages=[], max_retries=4)
    assert resp.choices[0].message.content == "fast"


# ── vision latch ─────────────────────────────────────────────────────────

async def test_vision_latch_stops_repeat_calls_after_404(fast_sleep):
    """Once the vision model 404s (tier doesn't include it) the pool must
    stop burning a call per image forever."""
    calls = {"n": 0}

    def handler(kw):
        calls["n"] += 1
        return _not_found_error()

    pool = _pool_with({"k1": handler, "k2": handler})
    out1 = await pool.transcribe_image("http://img/1.png", "describe")
    assert "vision unavailable" in out1
    assert pool._vision_dead is True
    n_after_first = calls["n"]
    out2 = await pool.transcribe_image("http://img/2.png", "describe")
    assert calls["n"] == n_after_first, \
        "vision-dead pool kept spending API calls on images"
    assert out2.startswith("[image sent:")


async def test_vision_success_returns_description(fast_sleep):
    pool = _pool_with({"k1": lambda kw: _chat_response("a cat meme")})
    out = await pool.transcribe_image("http://img/1.png", "describe")
    assert out == "a cat meme"
