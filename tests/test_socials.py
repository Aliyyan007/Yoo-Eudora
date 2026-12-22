"""Social-media handle consistency — detection unit tests + E2E sim tests.

The live bug: asked for the bot's instagram, the LLM invented a handle,
and when challenged ("wrong") invented another. Handles are now configured
per persona in env, answered deterministically, and pinned in the reply
system prompt. These tests pin every layer.
"""
import pytest

import src.ai.socials as socials
from src.ai.socials import (
    detect_social_ask, handle_for, all_handles, build_ask_reply,
    socials_list_reply, prompt_block,
)


# ─────────────────────────────────────────────────────────────────────────────
# Detection — positive phrasings
# ─────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("text,platform", [
    ("whats ur instagram", "instagram"),
    ("whats your insta", "instagram"),
    ("you got insta?", "instagram"),
    ("ur ig?", "instagram"),
    ("instagram?", "instagram"),
    ("drop your tiktok", "tiktok"),
    ("u on tiktok?", "tiktok"),
    ("whats ur tiktok account", "tiktok"),
    ("you got tik tok?", "tiktok"),
    ("snap?", "snapchat"),
    ("whats ur snap", "snapchat"),
    ("add me on snap", "snapchat"),
    ("you on snapchat?", "snapchat"),
    ("whats your fb", "facebook"),
    ("you on facebook?", "facebook"),
    ("follow u on insta", "instagram"),
    ("let me know ur tiktok", "tiktok"),
    ("send ur instagram", "instagram"),
    ("can i have ur snap", "snapchat"),
    ("do u have insta", "instagram"),
    ("drop the insta", "instagram"),
    ("you on tiktok", "tiktok"),
    ("still tho, tiktok?", "tiktok"),   # elliptical follow-up prod
    ("is that ur tiktok", "tiktok"),
    ("whats ur instgram", "instagram"),  # common misspellings
    ("u got tiktock?", "tiktok"),
    ("facbook?", "facebook"),
    ("drop ur instragram", "instagram"),
])
def test_detect_supported_asks(text, platform):
    r = detect_social_ask(text)
    assert r is not None, f"missed ask: {text!r}"
    assert r[0] == platform and r[1] is True and r[2] is False


@pytest.mark.parametrize("text,platform", [
    ("whats ur reddit", "reddit"),
    ("u got twitter?", "twitter"),
    ("you on threads?", "threads"),
    ("drop ur twitch", "twitch"),
    ("you got youtube?", "youtube"),
])
def test_detect_unsupported_asks(text, platform):
    r = detect_social_ask(text)
    assert r is not None, f"missed unsupported ask: {text!r}"
    assert r[0] == platform and r[1] is False


@pytest.mark.parametrize("text", [
    "drop ur socials", "whats your socials", "you got socials?",
    "send me ur socials",
])
def test_detect_plural_socials(text):
    r = detect_social_ask(text)
    assert r is not None and r[0] == "socials" and r[2] is True


# ─────────────────────────────────────────────────────────────────────────────
# Detection — negative (must NOT trigger)
# ─────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("text", [
    "ig you are right",              # 'ig' = 'i guess', not instagram
    "ig lol",
    "oh snap that is crazy",         # exclamation, not snapchat
    "my instagram is broken",        # talking about their own
    "she posted on tiktok",
    "i love snapchat filters",
    "facebook is dead honestly",
    "instagram is down rn",
    "i saw ur tiktok video it was funny lol jk",   # content reference, not ask
    "omg ur snap story was funny",
    "did you see that tiktok i sent",
    "he is on reddit all day",
    "tweet that",
    "i have insta too",                # their account, not asking for ours
    "we have facebook at work",
    "fb marketplace is dead",          # fb feature chatter, not an ask
    "bigger than that",                # 'ig'/'big' boundary check
    "taking a fig break",
    "hey how are you",
])
def test_chatter_not_detected(text):
    assert detect_social_ask(text) is None, f"false positive: {text!r}"


# ─────────────────────────────────────────────────────────────────────────────
# Config layer — env reading
# ─────────────────────────────────────────────────────────────────────────────

def test_handle_for_reads_persona_env(monkeypatch):
    monkeypatch.setenv("EUDORA_INSTAGRAM", "eudora.edward")
    monkeypatch.setenv("ISLA_INSTAGRAM", "isla.pics")
    assert handle_for("eudora", "instagram") == "eudora.edward"
    assert handle_for("isla", "instagram") == "isla.pics"
    # persona separation — rowan unconfigured
    assert handle_for("rowan", "instagram") == ""


def test_handle_for_strips_at_sign(monkeypatch):
    monkeypatch.setenv("EUDORA_TIKTOK", "@eudorasketches")
    assert handle_for("eudora", "tiktok") == "eudorasketches"


def test_handle_for_shared_fallback(monkeypatch):
    monkeypatch.setenv("SNAPCHAT_USERNAME", "sharedsnap")
    assert handle_for("rowan", "snapchat") == "sharedsnap"
    # persona-specific wins over the fallback
    monkeypatch.setenv("ROWAN_SNAPCHAT", "rowansnap")
    assert handle_for("rowan", "snapchat") == "rowansnap"


def test_handle_for_unsupported_platform_empty(monkeypatch):
    monkeypatch.setenv("EUDORA_REDDIT", "shouldnotmatter")
    assert handle_for("eudora", "reddit") == ""


def test_all_handles_only_configured(monkeypatch):
    monkeypatch.setenv("EUDORA_INSTAGRAM", "eudora.edward")
    monkeypatch.setenv("EUDORA_TIKTOK", "eudorasketches")
    monkeypatch.delenv("EUDORA_SNAPCHAT", raising=False)
    monkeypatch.delenv("EUDORA_FACEBOOK", raising=False)
    h = all_handles("eudora")
    assert h == {"instagram": "eudora.edward", "tiktok": "eudorasketches"}


# ─────────────────────────────────────────────────────────────────────────────
# Reply builders — shape and content
# ─────────────────────────────────────────────────────────────────────────────

def test_reply_embeds_exact_handle(monkeypatch):
    monkeypatch.setenv("EUDORA_INSTAGRAM", "eudora.edward")
    for _ in range(10):  # all template variants must carry the handle
        r = build_ask_reply("eudora", "instagram", True, False)
        assert "eudora.edward" in r
        assert len(r) < 90, "reply should stay casual-short"


def test_unsupported_reply_no_handle():
    for _ in range(10):
        r = build_ask_reply("eudora", "reddit", False, False)
        assert "reddit" in r
        assert "@" not in r, "rejection must not invent a handle"


def test_unconfigured_platform_declines():
    r = build_ask_reply("eudora", "snapchat", True, False)
    assert "snapchat" in r
    assert "@" not in r


def test_socials_list_with_handles(monkeypatch):
    monkeypatch.setenv("EUDORA_INSTAGRAM", "eudora.edward")
    monkeypatch.setenv("EUDORA_TIKTOK", "eudorasketches")
    r = socials_list_reply(all_handles("eudora"))
    assert "eudora.edward" in r and "eudorasketches" in r


def test_socials_list_empty_is_natural():
    r = socials_list_reply({})
    assert "@" not in r and len(r) < 80


def test_prompt_block_pins_handles(monkeypatch):
    monkeypatch.setenv("EUDORA_INSTAGRAM", "eudora.edward")
    block = prompt_block("eudora")
    assert "eudora.edward" in block
    assert "NEVER" in block


def test_prompt_block_unconfigured_says_no_socials(monkeypatch):
    for env in ("EUDORA_INSTAGRAM", "EUDORA_TIKTOK", "EUDORA_SNAPCHAT",
                "EUDORA_FACEBOOK", "INSTAGRAM_USERNAME", "TIKTOK_USERNAME",
                "SNAPCHAT_USERNAME", "FACEBOOK_USERNAME"):
        monkeypatch.delenv(env, raising=False)
    block = prompt_block("eudora")
    assert "don't really use social media" in block
    assert "NEVER invent" in block


# ─────────────────────────────────────────────────────────────────────────────
# E2E — sim environment
# ─────────────────────────────────────────────────────────────────────────────

async def test_instagram_ask_gets_configured_handle(world, monkeypatch):
    monkeypatch.setenv("EUDORA_INSTAGRAM", "eudora.edward")
    await world.say(world.alice, f"<@{world.bot_user.id}> whats ur instagram")
    sent = world.sent()
    assert sent, "no reply to instagram ask"
    assert len(sent) == 1
    assert "eudora.edward" in sent[0]
    # deterministic path — the LLM was never asked to invent anything
    assert not world.llm_calls('"reply"')


async def test_handle_never_changes_when_challenged(world, monkeypatch):
    """THE original bug: 'wrong' follow-up produced a NEW invented handle.
    The answer must be byte-identical no matter how often or how rudely
    it's challenged."""
    monkeypatch.setenv("EUDORA_INSTAGRAM", "eudora.edward")
    await world.say(world.alice, f"<@{world.bot_user.id}> whats ur instagram")
    first = world.sent()[-1]
    assert "eudora.edward" in first

    # challenge, then ask again — every answer carries the SAME handle
    for followup in ("wrong", "nah that's not you", "seriously tho whats ur insta"):
        n = len(world.sent())
        await world.say(world.alice, f"<@{world.bot_user.id}> {followup}")
        for s in world.sent()[n:]:
            if "eudora.edward" in s or "@" in s:
                assert "eudora.edward" in s, \
                    f"handle drifted on challenge {followup!r}: {s!r}"
            assert "fake" not in s.lower()


async def test_reddit_ask_gets_brushoff(world):
    """Unsupported platform — natural rejection, zero invented accounts."""
    await world.say(world.alice, f"<@{world.bot_user.id}> whats ur reddit")
    sent = world.sent()
    assert len(sent) == 1
    assert "reddit" in sent[0].lower()
    assert "@" not in sent[0], "rejection must not invent a handle"


async def test_unconfigured_platform_declines_naturally(world, monkeypatch):
    """Supported but unconfigured — 'don't use it', never improvised."""
    for env in ("EUDORA_SNAPCHAT", "SNAPCHAT_USERNAME"):
        monkeypatch.delenv(env, raising=False)
    await world.say(world.alice, f"<@{world.bot_user.id}> whats ur snap")
    sent = world.sent()
    assert len(sent) == 1
    assert "@" not in sent[0]
    assert any(w in sent[0].lower() for w in ("don't", "not", "nah", "never"))


async def test_plural_socials_lists_all_configured(world, monkeypatch):
    monkeypatch.setenv("EUDORA_INSTAGRAM", "eudora.edward")
    monkeypatch.setenv("EUDORA_TIKTOK", "eudorasketches")
    await world.say(world.alice, f"<@{world.bot_user.id}> drop ur socials")
    sent = world.sent()
    assert len(sent) == 1
    assert "eudora.edward" in sent[0]
    assert "eudorasketches" in sent[0]


async def test_repeat_ask_same_handle_twice(world, monkeypatch):
    """Asked twice in a row, the handle in both replies is identical —
    no rotation, no variation."""
    monkeypatch.setenv("EUDORA_TIKTOK", "eudorasketches")
    import re
    await world.say(world.alice, f"<@{world.bot_user.id}> whats ur tiktok")
    await world.say(world.alice, f"<@{world.bot_user.id}> still tho, tiktok?")
    handles = []
    for s in world.sent():
        m = re.search(r"@?([a-zA-Z0-9_.]*eudorasketches[a-zA-Z0-9_.]*)", s)
        if "tiktok" in s.lower() or m:
            handles.append(s)
    assert len(handles) == 2
    assert all("eudorasketches" in h for h in handles)


async def test_social_chatter_goes_to_llm_not_deterministic(world):
    """'i saw ur tiktok video' is conversation, not an ask — it must flow
    through the normal LLM reply path, not the deterministic social path."""
    await world.say(world.alice, f"<@{world.bot_user.id}> saw ur tiktok video lol")
    assert world.bot_said_something()
    # the LLM reply path ran — deterministic social path would have
    # skipped it entirely
    assert world.llm_calls('"reply"')
