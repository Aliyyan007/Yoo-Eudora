"""Social-media handle consistency — the bot's off-Discord identity.

Problem: asked "what's your instagram", the LLM invented a handle — and
when challenged ("wrong"), invented ANOTHER one. A real person's handles
are fixed facts, so they're configured per persona in the env file:

    EUDORA_INSTAGRAM=eudora.edward
    EUDORA_TIKTOK=eudorasketches
    ISLA_SNAPCHAT=isla.snaps
    ROWAN_INSTAGRAM=rowanhayes

Supported platforms: instagram, tiktok, snapchat, facebook. Anything else
(reddit, twitter, youtube...) gets a natural "don't use that" brush-off —
the bot never invents accounts it doesn't have.

Three layers of consistency:
1. ``detect_social_ask`` + the deterministic reply path in discord_client —
   asks answered with the exact configured handle, no LLM involved.
2. ``prompt_block`` injects the handles into the reply system prompt so
   phrasings the regex misses still come out consistent.
3. Unconfigured/unsupported platforms get a fixed "not on there" answer,
   so the bot never improvises one.
"""
from __future__ import annotations

import os
import random
import re
from typing import Optional, Tuple

# ── Platform table ────────────────────────────────────────────────────────────
# canonical -> (env suffix, display name, alias regex fragment)
# Aliases are matched case-insensitively. Deliberately tight: 'sc' and 'x'
# are too noisy in casual text ('x' is a kiss sign-off).
SUPPORTED = {
    "instagram": ("INSTAGRAM", "instagram",
                  r"instagram|insta|ig|instgram|instragram|istagram"),
    "tiktok":    ("TIKTOK", "tiktok", r"tiktok|tik\s*tok|tiktock|tikotk"),
    "snapchat":  ("SNAPCHAT", "snapchat", r"snapchat|snap"),
    "facebook":  ("FACEBOOK", "facebook", r"facebook|fb|facbook|faceboook"),
}

# Platforms the bot does NOT use — asking for these gets a brush-off.
UNSUPPORTED = {
    "reddit":    r"reddit|redditt",
    "twitter":   r"twitter|tweet",
    "youtube":   r"youtube|yt\s+channel",
    "twitch":    r"twitch",
    "threads":   r"threads\s+app|on\s+threads",
    "telegram":  r"telegram",
    "whatsapp":  r"whatsapp|whats\s*app",
    "pinterest": r"pinterest",
    "linkedin":  r"linkedin",
    "bereal":    r"bereal|be\s*real",
    "tumblr":    r"tumblr",
    "discord":   r"discord\s+(?:handle|username|tag|acc|account)",
}

# Per-platform compiled patterns — a single giant alternation would shred
# fragments that contain their own groups/alternations.
def _compile(table, supported):
    out = []
    for key, val in table.items():
        frag = val[2] if supported else val
        out.append((key, supported, re.compile(r"\b(?:" + frag + r")\b", re.IGNORECASE)))
    return out

_PLATFORM_RES = _compile(SUPPORTED, True) + _compile(UNSUPPORTED, False)

# Ask-context markers — a platform mention only counts as an ask when the
# message is clearly after the BOT's handle. Keeps "ig you're right" and
# "oh snap" out.
_ASK_RE = re.compile(
    r"(?:"
    r"(?:your|ur)\s+\w{0,12}\s*$|"                    # trailing 'your X'
    r"(?:whats|what'?s|wats|wat'?s|wot'?s)\s+(?:ur|your|the)?\s*$|"
    r"(?:do\s+)?(?:u|you)\s+(?:got|have|on)\s*$|"
    r"(?:u|you)\s+got\s+(?:an?\s+)?$|"
    r"(?:drop|send|share|give|gimme|lmk|let\s+me\s+know)\s+(?:me\s+)?(?:ur|your|the)?\s*$|"
    r"(?:add|follow)\s+(?:(?:me|u|you)\s+)?(?:on\s+)?$"
    r")", re.IGNORECASE)

_SOCIALS_WORD_RE = re.compile(r"\bsocials?\b", re.IGNORECASE)

# The bare-question form: message is (almost) just the platform name.
def _is_bare_platform_ask(text: str, alias_match: re.Match) -> bool:
    rest = (text[:alias_match.start()] + text[alias_match.end():]).strip()
    return bool(re.fullmatch(r"[\s\W]{0,6}", rest))


def detect_social_ask(text: str) -> Optional[Tuple[str, bool, bool]]:
    """Detect a 'what's your <platform>' ask directed at the bot.

    Returns (platform, supported, plural) or None:
      platform  — canonical key ('instagram', 'reddit', ...) or 'socials'
      supported — True for instagram/tiktok/snapchat/facebook
      plural    — True when they asked for 'socials' generally
    """
    if not text:
        return None
    t = text.lower().strip()

    # "your socials" / "drop ur socials" — the plural ask
    if _SOCIALS_WORD_RE.search(t):
        if re.search(r"(?:your|ur|drop|send|share|give|gimme|whats|what'?s|any|got|you)\b", t) \
                or t.rstrip("? ").endswith("socials") or t.rstrip("? ").endswith("social"):
            return ("socials", True, True)

    # Earliest platform mention across every pattern — multi-platform
    # messages key off the first one.
    best = None  # (start, platform, supported, match)
    for key, supported, rx in _PLATFORM_RES:
        m = rx.search(t)
        if m and (best is None or m.start() < best[0]):
            best = (m.start(), key, supported, m)
    if best is None:
        return None
    start, platform, supported, m = best

    # Ask-context gate: platform mention alone isn't an ask.
    before = t[:start]
    # "ur tiktok video/page/post" is them talking ABOUT content, not asking
    # for a handle — unless it's a direct whats-your question.
    after = t[m.end():]
    if re.match(r"\s+(?:videos?|posts?|page|content|stories|story|reels?|"
                r"clips?|comments?|dms?|profile|pics?)\b", after) \
            and not re.search(r"(?:whats|what'?s|wats)\s+(?:ur|your|the)?\s*$", before):
        return None
    if _is_bare_platform_ask(t, m):
        return (platform, supported, False)
    # Elliptical follow-up — "still tho, tiktok?", "wait, insta?" — the
    # message ENDS on the platform name with a question mark and is too
    # short to be anything but a prod for the handle. No '?' → statement
    # ("she posted on tiktok"), not an ask.
    if "?" in after and re.fullmatch(r"[\s\W]{0,5}", after) \
            and len(t) < 40 and len(t.split()) <= 6:
        return (platform, supported, False)
    if _ASK_RE.search(before):
        return (platform, supported, False)
    # '?' with a possessive/you anywhere — "you got snap?", "ur insta?"
    if "?" in t and re.search(r"\b(?:ur|your|you|u|got|have|on)\b", before):
        return (platform, supported, False)
    return None


# ── Configured handles ────────────────────────────────────────────────────────

def handle_for(persona_id: str, platform: str) -> str:
    """The configured handle for persona+platform, '' when unset.
    Env key: {PERSONA}_{PLATFORM} — e.g. EUDORA_INSTAGRAM. A shared
    fallback {PLATFORM}_USERNAME applies to all personas."""
    if platform not in SUPPORTED:
        return ""
    suffix = SUPPORTED[platform][0]
    v = os.environ.get(f"{persona_id.upper()}_{suffix}", "").strip()
    if not v:
        v = os.environ.get(f"{suffix}_USERNAME", "").strip()
    return v.lstrip("@").strip()


def all_handles(persona_id: str) -> dict:
    """{platform: handle} for every configured supported platform."""
    return {p: h for p in SUPPORTED if (h := handle_for(persona_id, p))}


# ── Natural replies ───────────────────────────────────────────────────────────
# Varied templates so the same answer doesn't read copy-pasted across a
# server, but the HANDLE inside never changes.

_GIVE_TEMPLATES = [
    "it's {at}{h} — barely post on there tbh",
    "{at}{h} — don't expect much, i never post",
    "oh it's {at}{h}",
    "yeah it's {at}{h}",
    "{at}{h} — fair warning it's mostly dead",
    "it's just {at}{h}",
]

_NOUSE_TEMPLATES = [
    "nah i don't really use {p}",
    "don't have {p} tbh",
    "nah i'm not on {p}",
    "i don't use {p} honestly",
    "{p}? nah not my thing",
]

_REJECT_TEMPLATES = [
    "nah i don't use {p}",
    "not on {p} tbh",
    "i don't have {p} lol",
    "nah, never got into {p}",
]


def social_reply(platform: str, handle: str) -> str:
    """The handle-giving reply — casual, handle verbatim inside."""
    t = random.choice(_GIVE_TEMPLATES)
    return t.format(at="@", h=handle, p=platform)


def no_account_reply(platform: str) -> str:
    """Supported platform but no handle configured — don't use it."""
    return random.choice(_NOUSE_TEMPLATES).format(p=platform)


def unsupported_reply(platform: str) -> str:
    """Unsupported platform — the bot isn't on there at all."""
    return random.choice(_REJECT_TEMPLATES).format(p=platform)


def socials_list_reply(handles: dict) -> str:
    """The plural 'your socials' answer — all configured handles in one
    casual line. Falls back to a 'just here' when nothing is configured."""
    if not handles:
        return random.choice([
            "honestly just on here — don't really do socials",
            "nah i barely use socials, discord's about it",
            "not really on anything tbh, just here",
        ])
    parts = [f"{SUPPORTED[p][1]}'s @{h}" for p, h in handles.items()]
    return ", ".join(parts) + " — that's about it tbh"


def build_ask_reply(persona_id: str, platform: str,
                    supported: bool, plural: bool) -> str:
    """Top-level reply router for a detected ask."""
    if plural:
        return socials_list_reply(all_handles(persona_id))
    if not supported:
        return unsupported_reply(platform)
    handle = handle_for(persona_id, platform)
    if handle:
        return social_reply(platform, handle)
    return no_account_reply(platform)


# ── Prompt injection ──────────────────────────────────────────────────────────

def prompt_block(persona_id: str) -> str:
    """System-prompt lines pinning the persona's handles — covers ask
    phrasings the regex misses and follow-up challenges ('wrong', 'that's
    not you') that flow through the normal LLM reply."""
    handles = all_handles(persona_id)
    if handles:
        listing = ", ".join(f"{p} = @{h}" for p, h in handles.items())
        return (
            f"\nYOUR SOCIALS (fixed facts — NEVER deviate or invent new ones): {listing}. "
            "If asked for one of these, give it exactly as written. If asked for a platform "
            "NOT listed here (reddit, twitter, snapchat if unlisted, etc.) you simply don't "
            "use it — say so casually. NEVER make up or change a username, even when someone "
            "says you got it wrong — your handles don't change."
        )
    return (
        "\nSOCIALS: you don't really use social media outside discord — no instagram, "
        "tiktok, snapchat, facebook or anything else. If asked, say you don't use it. "
        "NEVER invent a username."
    )
