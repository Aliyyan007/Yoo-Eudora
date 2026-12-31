"""
Main Discord client — the heart of the AI persona system.
Handles: message events, reactions, AFK simulation, daily caps,
mood management, memory updates, channel scanning, and more.
"""
import re
import json
import os
import random
import asyncio
import time
from collections import OrderedDict, deque
from typing import Dict, Optional, Set
from loguru import logger
import discord

from .ai import reply as ai_reply
from .ai import d1_memory as mem  # D1-backed memory (falls back to JSON if D1 unavailable)
from .ai import server_directory
from .ai import search as web_search
from .ai.mood import MoodEngine, MOODS
from .ai.engagement import EngagementEngine
from .ai.sentiment import detect_sentiment, get_sentiment_timing_modifier, get_sentiment_context, detect_loneliness
from .ai.commands import detect_command
from .ai.action_bridge import get_action_worker
from .ai.msg_cache import get_cache
from .ai.vc_manager import get_vc_manager, find_active_voice_channels, find_user_voice_channel, detect_vc_join_request
try:
    from .voice import VoiceManager
    from .voice.tts import TTSConfig
except ImportError as _voice_err:
    VoiceManager = None
    TTSConfig = None
    _VOICE_IMPORT_ERROR = _voice_err
else:
    _VOICE_IMPORT_ERROR = None
from .ai.mention_system import get_mention_manager
from .ai.abuse_handler import get_abuse_handler, is_bot_accusation
from .ai import output_guard
from .ai import relationship
from .ai.multi_message import determine_message_count, split_into_messages, detect_conversation_nature
from .ai.channel_nature import analyze_channel_nature, get_cached_nature, get_nature_summary
from .ai.reactions import react_to_message, select_emoji, get_tracker, persona_emoji_ok
from .ai.stickers_gifs import get_sticker_manager, get_gif_manager, is_gif_request
from .ai import human_timing
from .ai import sleep_schedule
from .ai import socials
from .ai import typos as _typos
from .ai.status_manager import get_status_manager
from .ai.user_behavior import should_store_message, extract_potential_facts, get_engagement_tracker
from .ai.unanswered_questions import get_unanswered_tracker, is_question
from .ai.owner_system import get_owner_context, get_non_owner_command_context, detect_command_attempt, get_owner_tracker, is_owner
from .ai.re_engagement import get_ping_controller, get_re_engagement_tracker, select_online_user, invites_response
from .ai.engagement_log import get_engagement_log
from .ai.conversational_initiative import (
    get_engagement_analyzer, get_conversational_initiative_context,
    flush_engagement_profiles,
)
from .ai.welcome_system import get_welcome_system
from .ai.social_dynamics import AmbientSignals, ambient_reply_chance
from .ai.addressee import get_tracker as get_addressee_tracker
from .ai import metrics
from .channel_scanner import (
    can_speak_in, is_skip_channel,
    fetch_guild_rules, scan_guild,
)
from .proactive_messaging import ProactiveMessenger


URL_PATTERN = re.compile(r'https?://\S+')


def _own_persona_ids() -> Set[int]:
    """All rotating persona account ids known to this process.

    Imported lazily because persona runtime and the Discord client have a
    circular lifecycle dependency during startup/rotation.
    """
    try:
        from .persona import runtime as prt
        return set(prt.own_user_ids())
    except Exception:
        return set()

# In-character refusals for friend-request asks — the bot can never accept
# or send them, and the LLM used to hallucinate "sure, accepted". A human
# who doesn't add people just brushes it off like this.
_FRIEND_REQ_REFUSALS = [
    "nah i don't really add people on here, just talk here",
    "i don't do friend requests on this acc tbh — here is fine tho",
    "lol nah i'm good, we can just chat in here",
    "don't really accept friend reqs, nothing personal",
    "nah mb, i barely use the friends list — just message here",
]

# ── Safety / rate-limit constants ─────────────────────────────────────────────
CHANNEL_COOLDOWN_S = 8      # seconds between replies in same channel
DM_COOLDOWN_S = 12          # seconds between DM replies
DAILY_CAP_PER_CH = 60       # max replies per channel per day
DAILY_CAP_GLOBAL = 400      # max replies globally per day

# Behavior knobs declared in config/config.yaml — the yaml is loaded once
# lazily (main.py owns the primary parse) so these keys actually work.
_BEHAVIOR_CFG: dict | None = None


def _behavior(key: str, default: float) -> float:
    global _BEHAVIOR_CFG
    if _BEHAVIOR_CFG is None:
        _BEHAVIOR_CFG = {}
        try:
            import yaml as _yaml
            _p = os.path.join(
                os.path.dirname(os.path.dirname(__file__)),
                "config", "config.yaml")
            with open(_p, "r", encoding="utf-8") as f:
                _BEHAVIOR_CFG = _yaml.safe_load(f) or {}
        except Exception:
            _BEHAVIOR_CFG = {}
    try:
        return float(_BEHAVIOR_CFG.get(key, default))
    except (TypeError, ValueError):
        return default

# ── Greeting detection ────────────────────────────────────────────────────────
# When someone says hi/hello/heya etc. in ANY channel, the bot responds.
# This makes the bot feel welcoming and alive across the whole server.
GREETING_PATTERNS = re.compile(
    r'^(?:'
    r'h+i+\b|h+e+l+l+o+\b|h+e+y+a*\b|h+i+y+a+\b|'
    r'y+o+\b|s+u+p+\b|w+a+s+s+u+p+\b|w+h+a+t+\s*\'?s+\s*u+p+\b|'
    r'h+o+l+a+\b|h+i+y+a+\b|g+o+o+d+\s+m+o+r+n+i+n+g+\b|'
    r'g+o+o+d+\s+a+f+t+e+r+n+o+o+n+\b|g+o+o+d+\s+e+v+e+n+i+n+g+\b|'
    r'h+e+l+l+o+w+\b|h+e+y+y+\b|h+e+y+\b'
    r')[!?.~]*\s*$',
    re.IGNORECASE,
)


def is_greeting(text: str) -> bool:
    """Check if a message is a greeting (hi, hello, heya, yo, sup, etc.)."""
    text = text.strip().lower()
    if not text or len(text) > 30:
        return False
    # Quick check before regex
    first_word = text.split()[0] if text.split() else ""
    quick_greetings = {"hi", "hello", "hey", "heya", "hiya", "yo", "sup",
                       "wassup", "hola", "hey", "heyy", "hii", "hiii", "hiiii",
                       "helloo", "heyaa", "yoo", "yooo"}
    if first_word in quick_greetings:
        return True
    return bool(GREETING_PATTERNS.match(text))


# Bare "wbu?/hru?/wyd?" bursts — fine once, robotic when it follows every reply
_GENERIC_FOLLOWUP_STEMS = {"wbu", "hbu", "hru", "wyd", "u", "you", "wby", "hby"}


def _is_generic_followup(text: str) -> bool:
    """True for short bare follow-up pings like 'wbu?', 'wbu lmao', 'u?'."""
    words = re.sub(r'[^a-z\s?]', '', text.lower()).split()
    return 0 < len(words) <= 4 and words[0].rstrip('?') in _GENERIC_FOLLOWUP_STEMS


# Pure acknowledgements — replying to every "lol" is how a bot gives itself
# away; these deserve a reaction at most, not a typed reply.
_ACK_WORDS = {
    "lol", "lmao", "lmfao", "xd", "haha", "hahaha", "hehe", "ok", "okay",
    "k", "kk", "oh", "ah", "bruh", "bro", "chill", "ofc", "man", "mate",
    "yeah", "ya", "yea", "yep", "nah", "nope", "true", "fr", "same",
    "nice", "cool", "damn", "real", "based", "w", "l", "rip", "hmm", "hm",
    "mhm", "sure", "alr", "aight", "ight", "oof", "wow",
}


def _is_low_content(text: str) -> bool:
    """True for acknowledgements / emoji-only noise that doesn't merit a
    typed reply ("lol", "ofc man", "😂", "...."). Questions always count as
    content — a bare "?" still wants an answer."""
    if not text:
        return False
    if "?" in text:
        return False
    if not any(c.isalnum() for c in text):
        return True  # "....", "😂", "🥀"
    words = re.findall(r"[a-z']+", text.lower())
    return 1 <= len(words) <= 3 and all(w in _ACK_WORDS for w in words)


# Wind-down: how many messages the OTHER person has sent in the current
# conversation burst before dry closers trigger the wrap-up path.
# Base 40 — the threshold stretches toward 80 while they're clearly still
# invested (asking questions back, writing real lines, not going dry).
_WRAP_STREAK_MIN = 40
_WRAP_STREAK_MAX = 80
# How long we stay quiet on their ambient lines after wrapping a convo.
_WRAP_QUIET_S = 900

_CLOSING_PHRASES = (
    "hmm okay fine", "hmm ok fine", "hmm ok", "okay fine", "ok fine",
    "fine", "hmm", "ok", "okay", "alright", "aight", "ight", "ig",
    "i see", "gotcha", "sure", "fair enough", "makes sense", "cool",
    "nice", "interesting", "i'm glad", "im glad", "glad", "glad too",
    "sounds good", "sounds nice", "thanks", "thank you", "ty", "tysm",
    "anyways", "anyway", "for sure", "that's fair", "k", "kk", "yep",
    "yeah ok", "yea ok", "yeah sure", "yea sure", "no worries", "true",
    "really.", "mhm", "mm", "understood",
)


def _is_closing(text: str) -> bool:
    """True for short dry/closing lines — 'hmm okay fine', 'i'm glad too.
    really.', 'fair enough'. The other person is winding the convo down.
    Questions and longer messages never count as closers."""
    t = (text or "").strip().lower()
    if not t or "?" in t or len(t) > 45:
        return False
    t = t.strip(".!…~ \t")
    if t in _CLOSING_PHRASES:
        return True
    # phrase + small tail ("i'm glad too. really.", "ok fine lol")
    words = t.split()
    return len(words) <= 6 and any(
        t == p or t.startswith(p + " ") or t.endswith(" " + p) or f" {p} " in t
        for p in _CLOSING_PHRASES if " " in p or len(p) > 2
    )


def _read_delay_seconds(text: str) -> float:
    """How long a human needs to physically READ the incoming message.
    Casual skim pace ≈ 12–16 chars/sec — a 300-char paragraph takes
    ~20-25s to absorb before the reply even starts forming. Short lines
    stay snappy (the old 0.4–3s window)."""
    n = len(text or "")
    if n < 20:
        return random.uniform(0.4, 1.5)
    if n < 80:
        return random.uniform(1.0, 3.0)
    return min(n / random.uniform(12.0, 16.0), 22.0)


def _think_delay_seconds(text: str) -> float:
    """Comprehension beat — how hard the message is to ANSWER, not just read.
    Questions, advice asks, math, multi-clause paragraphs and heavy topics
    all buy thinking time; banter and greetings buy none."""
    t = (text or "").lower()
    if not t:
        return 0.0
    score = 0.0
    # Questions — each one needs an actual answer formed
    q_marks = t.count("?")
    if q_marks:
        score += min(1.5 + 0.75 * (q_marks - 1), 4.0)
    # Opinion / advice / explanation asks — real thinking
    if re.search(
            r"\b(what do (?:you|u) think|wdyt|should i|what should i|"
            r"how do (?:i|you|u)|which one|which is better|help me|advice|"
            r"opinion|thoughts|why do|why does|explain|difference between)\b", t):
        score += 2.5
    # Numbers / math — compute time
    if re.search(r"\d\s*[+\-*/x=]\s*\d|\b(?:how much|how many|calculate|"
                 r"percent|average|total)\b", t):
        score += 2.0
    # Multi-clause paragraph — parse effort before composing a reply
    if len(t) > 120 or t.count(",") >= 2 or " because " in t or " but " in t:
        score += 1.0
    if len(t) > 220:
        score += 1.5
    # Emotionally heavy — a beat of care before answering
    if re.search(r"\b(sad|depressed|died|death|broke up|breakup|miss (?:her|him|them)|"
                 r"anxious|scared|cry(?:ing)?|lost|hurt|grieving)\b", t):
        score += 1.5
    if score <= 0:
        return 0.0
    return min(random.uniform(0.8, 1.2) * score, 9.0)


def dynamic_reply_chance() -> float:
    """
    Return a reply probability tuned to the time of day.
    Lower chances = bot is more selective, sounds less like an AI that
    responds to everything. Tuned for natural human-like participation.
    """
    from .utils.delays import uk_now
    hour = uk_now().hour
    if 22 <= hour or hour < 2:    # 10 PM - 2 AM (peak)
        return 0.35
    elif 18 <= hour < 22:          # 6 PM - 10 PM (evening)
        return 0.30
    elif 8 <= hour < 18:           # 8 AM - 6 PM (daytime)
        return 0.28
    else:                          # 2 AM - 8 AM (dead)
        return 0.12


def is_ignorable(message: discord.Message) -> bool:
    """Return True for bots, webhooks, sibling-persona accounts, or pure
    URL/emoji-only messages (but NOT images)."""
    if message.author.bot:
        return True
    if message.webhook_id:
        return True
    # Sibling persona accounts report author.bot=False (they're user
    # accounts) — without this, two personas online at once (rotation
    # overlap, second process) answer each other's greetings/loneliness
    # lines in a cross-bot feedback loop.
    if message.author.id in _own_persona_ids():
        return True
    # If message has image attachments, always process it
    if any(a.content_type and a.content_type.startswith("image/") for a in message.attachments):
        return False
    content = message.content.strip()
    if not content or len(content) < 2:
        return True
    # Strip URLs and custom emoji — if nothing left, skip
    stripped = URL_PATTERN.sub('', content).strip()
    stripped = re.sub(r'<a?:\w+:\d+>', '', stripped).strip()
    if len(stripped) < 2:
        return True
    return False


# Distress signals — we skip these to avoid insensitive AI responses
DISTRESS_SIGNALS = [
    "im a bad person", "i'm a bad person", "feel useless", "i'm useless",
    "im useless", "contribute nothing", "nobody needs me", "want to die",
    "wanna die", "kill myself", "end it", "give up", "can't go on",
    "horrible person", "worthless", "cant get out of bed", "no point",
]


# ── Login fingerprint (headers context) ─────────────────────────────────
# Before its first API call the client scrapes Discord's webapp (build
# number, UA, TLS target) via headers_context(). Those fetches have no
# hard timeout — a challenged/dropped datacenter IP hangs the whole login
# silently (the "running but never online" bug). Bound the scrape, cache
# the result, and fall back to a static fingerprint if it's unreachable.
_HEADERS_SCRAPE_TIMEOUT_S = float(os.getenv("HEADERS_SCRAPE_TIMEOUT_S", "25"))
_HEADERS_CACHE_PATH = os.path.join("data", "headers_context.json")
_HEADERS_CACHE_MAX_AGE_S = 14 * 86400
# Values captured live from HeadersContext.default() — the same dict the
# lib produces when the scrape succeeds. Bump if Discord rejects them.
_STATIC_BUILD_NUMBER = 637268
_STATIC_BROWSER_MAJOR = 150


def _fix_build_number(ctx):
    """The lib's internal fallback build number is a sentinel (9999) that
    screams 'bot'. If the scrape degraded to it, restore a real value and
    re-encode the super properties."""
    try:
        bn = (ctx.super_properties or {}).get('client_build_number')
        if bn in (None, 9999):
            ctx.super_properties['client_build_number'] = _STATIC_BUILD_NUMBER
            import base64
            ctx.encoded_super_properties = base64.b64encode(
                json.dumps(ctx.super_properties, separators=(',', ':')).encode()
            ).decode()
    except Exception:
        pass
    return ctx


def _static_headers_context():
    """Static HeadersContext identical in shape to default()'s own output."""
    import uuid
    HC = discord.HeadersContext
    bv, bn = _STATIC_BROWSER_MAJOR, _STATIC_BUILD_NUMBER
    props = {
        'os': 'Windows', 'browser': 'Chrome', 'device': '', 'system_locale': 'en-US',
        'browser_user_agent': HC.format_chromium_user_agent(bv),
        'browser_version': f'{bv}.0.0.0', 'os_version': '10',
        'referrer': '', 'referring_domain': '', 'referrer_current': '',
        'referring_domain_current': '', 'release_channel': 'stable',
        'client_build_number': bn, 'client_event_source': None,
        'has_client_mods': False, 'client_launch_id': str(uuid.uuid4()),
        'client_app_state': 'unfocused',
        'client_heartbeat_session_id': str(uuid.uuid4()),
        'launch_signature': HC.generate_launch_signature(),
    }
    return HC(
        platform='Windows', browser_type='chrome', browser_major_version=bv,
        super_properties=props,
        extra_gateway_properties={
            'is_fast_connect': False, 'gateway_connect_reasons': 'AppSkeleton'},
    )


async def _noop():
    """Placeholder for _spawn calls made after teardown — returns a
    finished task shape without doing work on a dead client."""
    return None


class AIPersonaClient(discord.Client):
    """
    The main AI persona Discord client.
    Simulates a real human user with moods, memory, and human-like behavior.
    """

    # ── Fingerprint scrape: bounded, cached, fallback ───────────────────
    def _load_cached_headers(self):
        """Return a HeadersContext from the disk cache if it's fresh."""
        try:
            with open(_HEADERS_CACHE_PATH, "r", encoding="utf-8") as f:
                d = json.load(f)
            if time.time() - float(d.get("saved_at", 0)) > _HEADERS_CACHE_MAX_AGE_S:
                return None
            return _fix_build_number(discord.HeadersContext(
                platform=d.get("platform", "Windows"),
                browser_type=d.get("browser_type", "chrome"),
                browser_major_version=int(d["browser_major_version"]),
                super_properties=d["super_properties"],
                encoded_super_properties=d.get("encoded_super_properties"),
                extra_gateway_properties=d.get("extra_gateway_properties") or {},
            ))
        except Exception:
            return None

    def _save_cached_headers(self, ctx) -> None:
        try:
            os.makedirs(os.path.dirname(_HEADERS_CACHE_PATH), exist_ok=True)
            with open(_HEADERS_CACHE_PATH, "w", encoding="utf-8") as f:
                json.dump({
                    "saved_at": time.time(),
                    "platform": ctx.platform,
                    "browser_type": ctx.browser_type,
                    "browser_major_version": ctx.browser_major_version,
                    "super_properties": ctx.super_properties,
                    "encoded_super_properties": ctx.encoded_super_properties,
                    "extra_gateway_properties": ctx.extra_gateway_properties,
                }, f)
        except Exception as e:
            logger.debug(f"headers context cache write failed: {e}")

    async def login(self, token):
        # Stage markers: "[connect] REST login…" -> fingerprint+REST auth.
        # Silence after this = scrape/API hang; "login OK" then silence =
        # gateway-stage hang (watchdog catches either at 120s).
        logger.info(f"[connect] {self.persona.id if self.persona else '?'} REST login…")
        r = await super().login(token)
        logger.info("[connect] REST login OK — opening gateway")
        return r

    async def headers_context(self):
        """Bounded fingerprint: cached context first, else scrape with a
        hard timeout, else static fallback — never hang the whole login
        on a webapp fetch a datacenter IP can't reach."""
        cached = self._load_cached_headers()
        if cached is not None:
            return cached
        try:
            ctx = await asyncio.wait_for(
                super().headers_context(), timeout=_HEADERS_SCRAPE_TIMEOUT_S)
            ctx = _fix_build_number(ctx)
            self._save_cached_headers(ctx)
            return ctx
        except Exception as e:
            logger.warning(
                f"Fingerprint scrape failed ({type(e).__name__}: {e}) — "
                "using static headers context")
            return _static_headers_context()

    def __init__(self, persona=None, **kwargs):
        # Stealth: don't chunk guilds at startup (minimizes API traffic)
        super().__init__(chunk_guilds_at_startup=False, **kwargs)

        # Which persona this client instance is running as. Rotation creates
        # a fresh client per account — everything below is per-persona state.
        if persona is None:
            from .persona.runtime import active as _active_persona
            persona = _active_persona()
        self.persona = persona
        self._pending_processed = False   # pending catch-up runs once per activation

        # Mood engine — restored per-persona so a returning account resumes
        # its last mood instead of reseeding random every activation
        self.mood_engine = MoodEngine(persona_id=self.persona.id)

        # Reply tracking
        self.last_replied: dict = {}       # channel_id -> timestamp
        self.last_sent: dict = {}          # channel_id -> last reply text
        self.reply_history: dict = {}      # channel_id -> deque of last 8 replies
        # Dedup window for inbound message ids. 200 ids evaporate in minutes
        # on a busy channel — an evicted id can be re-processed and answered
        # twice (replayed deferred items, history fetches).
        self.processed_msgs = OrderedDict()
        self._processed_msgs_max = 2000
        self.history_cache: dict = {}      # channel_id -> deque of last 40 messages

        # Daily message counters
        self.daily_count_ch: dict = {}
        self.daily_count_global: int = 0
        self.daily_reset_day: int = -1

        # AFK simulation
        self.afk_until: dict = {}          # channel_id -> timestamp when AFK ends

        # Backoff: when told to go away / not talked to, stop replying for 10 min
        self.backoff_until: dict = {}      # channel_id -> timestamp when backoff ends

        # Channel activity tracking (for proactive messaging)
        self.last_activity: dict = {}      # channel_id -> timestamp

        # Conversation stickiness: channel_id -> timestamp until which we
        # respond to ALL messages in that channel (no ping/reply needed).
        # Set when we reply, lasts 2 minutes. Keeps conversations flowing naturally
        # without creating a feedback loop where the bot answers everything.
        self.sticky_until: dict = {}      # channel_id -> timestamp

        # Multi-user conversation tracker: channel_id -> {user_id -> last_bot_interaction_ts}
        # Tracks when the bot last interacted with each specific user per channel.
        # Used to ensure the bot replies to users it pinged (even after sticky expires).
        self.conversation_tracker: Dict[str, Dict[str, float]] = {}

        # Wind-down state: per-channel per-user session streak (their msg
        # count in the current burst, resets after 45min silence), a small
        # window of their recent lines for the dynamic threshold, and the
        # quiet window set after we wrap up a long conversation.
        self._convo_streak: dict = {}   # ch_id -> {user_id -> (count, ts)}
        self._convo_recent: dict = {}   # ch_id -> {user_id -> deque(12)}
        self._wrap_quiet: dict = {}     # ch_id -> {user_id -> until_ts}

        # Rules cache: guild_id -> rules_text
        self.rules_cache: dict = {}

        # Bot's own profile
        self.my_profile_text: str = ""
        self.current_status_text: Optional[str] = None

        # Proactive messenger (set externally)
        self.proactive_messenger: Optional[ProactiveMessenger] = None

        # Bump scheduler (set externally)
        self.bump_scheduler = None

        # Engagement engine (MaiBot-pattern willingness scoring)
        self.engagement = EngagementEngine()

        # Message cache with TTL (3 days general, 2 months important)
        self.msg_cache = get_cache()

        # Addressee resolution — structural multi-party thread tracking so
        # open messages inside someone else's dyad don't get answered as if
        # they were meant for us. Process-wide singleton: the conversation
        # structure survives persona rotation.
        self.addressee = get_addressee_tracker()

        # VC (Voice Channel) manager (legacy — for text-based VC join/leave detection)
        self.vc_manager = get_vc_manager()

        # Voice manager (real-time voice conversation: VAD + ASR + LLM + TTS)
        self.voice_manager = None  # Initialized in on_ready() when we have self.user.id

        # Voice conversation history: guild_id -> deque of (speaker, text) turns.
        # Gives the LLM context across turns in a voice call so it doesn't treat
        # each utterance in isolation (makes replies feel like a real conversation).
        self.voice_history: dict = {}

        # Per-user cross-modal context — links a user's text messages with
        # their voice utterances so the bot connects what they typed and what
        # they said aloud. user_id -> deque[(ts, text)]
        self._user_recent_texts: dict = {}
        self._user_recent_voice: dict = {}

        # Recently-joined members (user_id -> join ts) — their messages get a
        # reply-probability boost so they integrate into normal engagement
        self._recent_joins: dict = {}

        # Designated engagement channels (TEXT_CHANNEL_IDS) — these are the
        # bot's home turf; utility-channel gates never silence them
        self._engage_channel_ids: set = set()
        _tc = os.getenv("TEXT_CHANNEL_IDS", "")
        for _p in _tc.replace(";", ",").split(","):
            _p = _p.strip()
            if _p.isdigit():
                self._engage_channel_ids.add(int(_p))

        # Mention system manager
        self.mention_manager = get_mention_manager()

        # Abuse handler
        self.abuse_handler = get_abuse_handler()

        # Status/bio manager
        self.status_manager = get_status_manager()

        # Unanswered question tracker
        self.unanswered_tracker = get_unanswered_tracker()

        # Speed multiplier (adjustable via "reply faster" / "slow down" commands)
        self._speed_multiplier = 1.0

        # Bot-suspicion windows: channel_id -> timestamp until which we keep
        # a low profile (someone accused/suspected the account of being a bot)
        self._bot_suspicion_until: dict[str, float] = {}

        # Per-channel send lock (prevent double-send race condition)
        self._sending_in_channel: Set[str] = set()
        # Per-channel message queue (messages that arrive while bot is typing)
        self._pending_messages: Dict[str, deque] = {}
        # Long-lived tasks spawned for this activation — cancelled on
        # teardown so rotation never leaves loops running on a dead client.
        # A set + done-callback discard keeps this bounded — a list grew
        # unboundedly and every spawn/done-callback scanned it O(n).
        self._spawned_tasks: set = set()
        # Named background loops (scan/status/re-engage/voice/...). on_ready
        # can fire again on gateway resume — keyed tracking makes respawn
        # idempotent AND self-healing when a loop dies unexpectedly.
        self._loop_tasks: Dict[str, asyncio.Task] = {}
        # Imperative-command cooldown ("ping @x" spam protection):
        # (channel_id, user_id) -> last accepted timestamp
        self._imperative_last: Dict[str, float] = {}
        # Per-message flag cache — bounded so it can't grow per message id
        self._msg_flags: Dict[int, dict] = {}

    # ── Message-id dedup ───────────────────────────────────────────────────

    def _mark_msg_processed(self, message_id: int) -> None:
        """Record an inbound id in a bounded LRU window."""
        mid = int(message_id)
        self.processed_msgs[mid] = None
        self.processed_msgs.move_to_end(mid)
        while len(self.processed_msgs) > self._processed_msgs_max:
            self.processed_msgs.popitem(last=False)

    def _is_msg_processed(self, message_id: int) -> bool:
        """True when this inbound id is still inside the dedup window."""
        mid = int(message_id)
        if mid not in self.processed_msgs:
            return False
        self.processed_msgs.move_to_end(mid)
        return True

    # ── Daily cap management ───────────────────────────────────────────────

    def _reset_daily_counters_if_needed(self):
        """Reset per-day message counters at the start of each new day."""
        import datetime
        today = datetime.date.today().toordinal()
        if today != self.daily_reset_day:
            self.daily_count_ch.clear()
            self.daily_count_global = 0
            self.daily_reset_day = today
            # Feature daily counters die at their cap without this — their
            # reset_daily methods existed but were never wired anywhere.
            try:
                from .ai.reactions import reset_daily_counters
                reset_daily_counters()
            except Exception:
                pass
            logger.info("Daily message counters reset")

    def can_send(self, ch_id: str) -> bool:
        """Return True if we are still under daily message caps."""
        self._reset_daily_counters_if_needed()
        if self.daily_count_global >= DAILY_CAP_GLOBAL:
            logger.debug(f"Global daily cap ({DAILY_CAP_GLOBAL}) reached — skipping")
            return False
        if self.daily_count_ch.get(ch_id, 0) >= DAILY_CAP_PER_CH:
            logger.debug(f"Channel daily cap ({DAILY_CAP_PER_CH}) reached for {ch_id}")
            return False
        return True

    def _wrap_threshold(self, ch_id: str, user_id: str) -> int:
        """Dynamic wind-down cutoff: base _WRAP_STREAK_MIN of their messages,
        stretching toward _WRAP_STREAK_MAX while they're clearly still
        invested — asking questions back, writing real sentences, keeping
        the convo alive. A dry chat wraps near the base; an engaged one
        earns the stretch."""
        n = _WRAP_STREAK_MIN
        try:
            recent = list(self._convo_recent.get(ch_id, {}).get(user_id, ()))
        except Exception:
            recent = []
        if not recent:
            return n
        q_ratio = sum(1 for t in recent if "?" in t) / len(recent)
        avg_len = sum(len(t) for t in recent) / len(recent)
        dry_ratio = sum(
            1 for t in recent if _is_low_content(t) or _is_closing(t)
        ) / len(recent)
        if q_ratio >= 0.2:          # still curious — asking things back
            n += 15
        if avg_len >= 60:           # writing real lines, not one-worders
            n += 15
        elif avg_len >= 30:
            n += 8
        if dry_ratio < 0.3:         # mostly substance, not acks/closers
            n += 10
        return min(n, _WRAP_STREAK_MAX)

    def record_send(self, ch_id: str):
        """Increment daily counters after a message is sent."""
        self.daily_count_ch[ch_id] = self.daily_count_ch.get(ch_id, 0) + 1
        self.daily_count_global += 1

    def _get_status_for_mood(self, mood: str) -> str:
        """
        Algorithmically generate a custom Discord status based on the bot's mood.
        Persona-voiced — three accounts sharing one status vocabulary is a
        fingerprint; each persona gets its own mood lines, with its own
        statuses pool as the fallback.
        """
        _BY_PERSONA = {
            "eudora": {
                "flat": "existing",
                "bored": "so bored innit",
                "giddy": "feeling good today",
                "hyped": "let's gooo",
                "chill": "vibing rn",
                "playful": "in a silly mood",
                "proud": "nailed it",
                "annoyed": "bruv allow it",
                "sad": "not feeling great",
                "angry": "don't even",
                "tired": "so tired rn",
                "curious": "thinking about stuff",
                "nostalgic": "reminiscing",
                "lonely": "anyone up?",
                "excited": "can't wait fr",
            },
            "isla": {
                "flat": "just here rn",
                "bored": "boreddd",
                "giddy": "in a great mood today",
                "hyped": "BUZZING rn",
                "chill": "cosy mode",
                "playful": "feeling silly",
                "proud": "did the thing!!",
                "annoyed": "ugh honestly",
                "sad": "bit down today",
                "angry": "not the day",
                "tired": "so sleepy",
                "curious": "deep in a wikipedia hole",
                "nostalgic": "in my feels about old songs",
                "lonely": "anyone free to chat?",
                "excited": "so excited rn",
            },
            "rowan": {
                "flat": "afk-ish",
                "bored": "bored out my mind",
                "giddy": "decent mood",
                "hyped": "locked in",
                "chill": "chilling",
                "playful": "menace mode",
                "proud": "went well actually",
                "annoyed": "not today",
                "sad": "bit of a rough one",
                "angry": "fuming quietly",
                "tired": "running on fumes",
                "curious": "reading up on stuff",
                "nostalgic": "on an old games kick",
                "lonely": "anyone on?",
                "excited": "proper looking forward to it",
            },
        }
        table = _BY_PERSONA.get(self.persona.id, _BY_PERSONA["eudora"])
        status = table.get(mood)
        if status:
            return status
        pool = getattr(self.persona, "statuses", None) or []
        return random.choice(pool) if pool else "just vibing"

    # ── Event handlers ─────────────────────────────────────────────────────

    def _spawn(self, coro) -> asyncio.Task:
        """Create a task tracked for teardown — rotation calls teardown() so
        loops never leak onto a closed client. A done-callback logs any
        task that dies unexpectedly — silent task death is invisible
        otherwise (e.g. a bump scheduler that stopped looping for good)."""
        if getattr(self, "_torn_down", False):
            # Teardown already ran — a trailing event (late gateway echo,
            # queued reply) must not spawn fresh work on a dead client. Close
            # the unscheduled coroutine or Python emits "never awaited".
            if asyncio.iscoroutine(coro):
                coro.close()
            t = asyncio.create_task(_noop())
            return t
        t = asyncio.create_task(coro)
        self._spawned_tasks.add(t)
        metrics.gauge("tasks.active", len(self._spawned_tasks))
        def _on_done(task):
            try:
                self._spawned_tasks.discard(task)
                metrics.gauge("tasks.active", len(self._spawned_tasks))
                if task.cancelled():
                    return
                exc = task.exception()
                if exc is not None:
                    metrics.incr("tasks.unexpected_failure")
                    logger.error(f"Background task died unexpectedly: {exc!r}")
            except Exception:
                pass
        t.add_done_callback(_on_done)
        return t

    def _ensure_loop(self, name: str, coro) -> asyncio.Task:
        """Spawn a named loop only if it isn't already running — on_ready
        can fire again on gateway resume, so unguarded _spawn()s would
        duplicate every background loop. Also self-healing: a loop that
        died (done + exception logged by _spawn) gets respawned."""
        t = self._loop_tasks.get(name)
        if t is not None and not t.done():
            return t
        self._loop_tasks[name] = self._spawn(coro)
        return self._loop_tasks[name]

    async def _offloop(self, fn, *args):
        """Run a blocking call (sync D1/memory/LLM wrappers) on the default
        executor — calling them directly on the loop stalls heartbeats for
        seconds at a time (each does real HTTP on a background loop)."""
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, lambda: fn(*args))

    async def teardown(self):
        """Cancel this persona's long-lived tasks before client.close().
        Called by the rotation supervisor before the next account connects."""
        self._torn_down = True
        # Per-client engines with their own loops — stop before task cancel
        try:
            self.engagement.stop()
        except Exception:
            pass
        # Action worker jobs queued under THIS client must not fire on it
        # after close — the worker survives rotation (rebinds to the next
        # client), its queued work must not.
        try:
            from .ai.action_bridge import get_action_worker
            worker = get_action_worker(self)
            if worker is not None:
                res = worker.cancel_for_client(self)
                if asyncio.iscoroutine(res):
                    await res
        except Exception:
            pass
        # Flush relationship stats — the 120s write-behind window otherwise
        # loses the tail of every activation's social data.
        try:
            flush = getattr(relationship, "flush_all", None)
            if flush:
                # flush_all performs synchronous storage writes. Keep the
                # rotation event loop responsive and bound the wait — worker
                # threads may finish their best-effort writes in background.
                await asyncio.wait_for(self._offloop(flush), timeout=10)
        except Exception:
            pass
        # Flush adaptive engagement EWMA profiles — otherwise the tail of
        # each activation relearns user warmth from scratch after rotation.
        try:
            await asyncio.wait_for(
                self._offloop(flush_engagement_profiles), timeout=10)
        except Exception:
            pass
        _pending_tasks = list(self._spawned_tasks)
        for t in _pending_tasks:
            t.cancel()
        for t in _pending_tasks:
            try:
                await t
            except asyncio.CancelledError:
                cur = asyncio.current_task()
                if cur is not None and cur.cancelling() > 0:
                    raise          # WE were cancelled — don't swallow it
            except Exception:
                pass
        self._spawned_tasks.clear()
        # Leave voice cleanly — a stranded voice connection would keep the
        # account visibly in-call while another persona is live. Bounded:
        # a stuck TTS/disconnect must not stall the whole rotation.
        try:
            if self.voice_manager:
                await asyncio.wait_for(
                    self.voice_manager.shutdown(self), timeout=15)
        except Exception:
            pass
        # Proactive messenger holds a running loop against this client
        try:
            if self.proactive_messenger:
                stop = getattr(self.proactive_messenger, "stop", None)
                if stop:
                    res = stop()
                    if asyncio.iscoroutine(res):
                        await res
        except Exception:
            pass

    async def on_ready(self):
        """Called when the bot is logged in and ready."""
        self._ready_count = getattr(self, "_ready_count", 0) + 1
        metrics.incr("ready.refire" if self._ready_count > 1 else "ready.initial",
                     persona=self.persona.id)
        logger.info(f"Logged in as {self.user.name} (ID: {self.user.id})")
        logger.info(f"Mood: {self.mood_engine.current_mood} | Groq keys: {ai_reply.llm.get_key_count()}")

        # Set Discord token for native GIF search
        get_gif_manager().set_discord_token(self.http.token)
        # GIF REST calls must ride the same egress proxy as the client —
        # a direct connection leaks the real host IP around DISCORD_PROXY.
        try:
            get_gif_manager().set_proxy(
                getattr(self, "proxy", None), getattr(self, "proxy_auth", None))
        except Exception:
            pass

        # Start engagement engine
        self.engagement.start()

        # ── Set up persona profile (bio + display name) ───────────────────
        # Update the Discord profile to match the ACTIVE persona
        try:
            _bio = self.persona.bio or ""
            _display_name = self.persona.full_name or self.persona.name

            # Update display name (global name) and bio. Only include fields
            # that have values — the lib's "unset" sentinel is MISSING; an
            # Ellipsis is truthy and lands in the payload, breaking the whole
            # edit (both fields lost).
            _edit_kwargs = {}
            if _display_name:
                _edit_kwargs["global_name"] = _display_name
            if _bio:
                _edit_kwargs["bio"] = _bio
            if _edit_kwargs:
                try:
                    await self.user.edit(**_edit_kwargs)
                    logger.info(f"Profile updated: name={_display_name}, bio={len(_bio)} chars")
                except Exception as e:
                    logger.warning(f"Could not edit profile (may need password): {e}")

            # Set custom status based on mood
            mood = self.mood_engine.current_mood
            status_text = self._get_status_for_mood(mood)
            if status_text:
                try:
                    activity = discord.CustomActivity(name=status_text)
                    await self.change_presence(activity=activity, status=discord.Status.online)
                    logger.info(f"Set custom status: {status_text}")
                except Exception as e:
                    logger.warning(f"Could not set custom status: {e}")
        except Exception as e:
            logger.warning(f"Persona profile setup failed: {e}")

        # Fetch our own profile
        try:
            profile = await self.fetch_user_profile(self.user.id)
            bio = getattr(profile, "bio", "") or ""
            pronouns = getattr(profile, "pronouns", "") or ""
            self.my_profile_text = f"My display name: {self.user.display_name}\n"
            self.my_profile_text += f"My name: {self.persona.full_name} (goes by {self.persona.name.capitalize()})\n"
            self.my_profile_text += f"My age: {self.persona.age}\n"
            self.my_profile_text += f"My location: {self.persona.location}\n"
            self.my_profile_text += f"My heritage: {self.persona.heritage}\n"
            if pronouns:
                self.my_profile_text += f"My pronouns: {pronouns}\n"
            if bio:
                self.my_profile_text += f"My bio/About Me: {bio}\n"
            logger.info(f"Fetched own profile (Bio: {len(bio)} chars)")
        except Exception as e:
            logger.warning(f"Failed to fetch own profile: {e}")
            self.my_profile_text = f"My display name: {self.user.display_name}\n"
            self.my_profile_text += f"My name: {self.persona.full_name} (goes by {self.persona.name.capitalize()})\n"

        # Scan all guilds: discover channels, fetch rules, learn styles.
        # Track via _spawn — an untracked create_task survives rotation and
        # keeps hitting the OLD client's closed session ("Session is closed").
        for guild in self.guilds:
            self._spawn(scan_guild(guild, self.rules_cache))

        # Start proactive messaging (idempotent across READY refires)
        if self.proactive_messenger:
            self._ensure_loop("proactive-monitor",
                              self.proactive_messenger.start_monitoring())
            self._ensure_loop("proactive-loop",
                              self.proactive_messenger.proactive_loop())

        # Start periodic status/bio updates
        self._ensure_loop("status-updates", self._status_update_loop())

        # Compact quantitative operations log — makes degradation visible
        # without relying on anecdotal scrolling through verbose logs.
        self._ensure_loop("metrics-log", self._metrics_log_loop())

        # Start re-engagement loop (check if no one replied to bot's messages)
        self._ensure_loop("re-engagement", self._re_engagement_loop())

        # Daily stale-memory sweep — bounds the context DB across time
        self._ensure_loop("memory-gc", self._memory_gc_loop())

        # Bump scheduler — spawned HERE, not at build time: its start()
        # awaits wait_until_ready(), which raises RuntimeError on an
        # un-initialised client (killed it ~0.2s after every activation).
        # The guard prevents double-spawn if on_ready fires again (resume),
        # and _user_stopped (set by the stop_bumping command) survives it —
        # a gateway resume must not resurrect a user-stopped scheduler.
        if (self.bump_scheduler and not self.bump_scheduler._running
                and not getattr(self.bump_scheduler, "_user_stopped", False)):
            self._spawn(self.bump_scheduler.start())

        # ── Initialize voice manager (real-time voice conversation) ────────
        try:
            fish_api_key = os.getenv("FISH_AUDIO_API_KEY", "")
            # Per-persona voice (FISH_AUDIO_VOICE_ID_ROWAN etc.) with the
            # shared default as fallback — each account sounds like itself
            fish_voice_id = (
                os.getenv(f"FISH_AUDIO_VOICE_ID_{self.persona.id.upper()}", "")
                or os.getenv("FISH_AUDIO_VOICE_ID", "")
            )
            if fish_api_key and fish_voice_id and VoiceManager is not None:
                # READY refires on gateway resume — recreating the manager
                # would orphan the old one with live pipelines + spawn a
                # duplicate monitor loop. Init once per client lifetime.
                if self.voice_manager is None:
                    tts_config = TTSConfig(
                        api_key=fish_api_key,
                        voice_id=fish_voice_id,
                        model=os.getenv("FISH_AUDIO_MODEL", "s2.1-pro-free"),
                    )
                    self.voice_manager = VoiceManager(
                        tts_config=tts_config,
                        on_transcript=self._handle_voice_transcript,
                        bot_id=self.user.id,
                        on_transcript_stream=self._stream_voice_transcript,
                        persona_gender=self.persona.gender,
                    )
                    logger.info("Voice manager initialized (Fish Audio TTS + VAD + ASR)")
                self._ensure_loop("voice-monitor",
                                  self.voice_manager.monitor_vcs(self))
            else:
                if VoiceManager is None:
                    logger.warning(f"Voice dependencies unavailable — voice disabled ({_VOICE_IMPORT_ERROR})")
                else:
                    logger.info("Voice manager not initialized (FISH_AUDIO_API_KEY or FISH_AUDIO_VOICE_ID not set)")
        except Exception as e:
            logger.warning(f"Voice manager init failed: {e}")

        # ── Persona registry + pending catch-up ──────────────────────────
        try:
            from .persona import runtime as _prt
            _prt.register_self(self.user.id, self.user.display_name)
            get_engagement_log().register_own_ids(_prt.own_user_ids())
            # The legacy VC manager is a process-level singleton — its
            # told_shy/current_vc state from the previous account must not
            # leak into this activation.
            self.vc_manager.reset_for_new_client()
            if not self._pending_processed:
                self._pending_processed = True
                self._spawn(self._process_pending_interactions())
            if not getattr(self, "_deferred_started", False):
                self._deferred_started = True
                self._spawn(self._deferred_replies_loop())
        except Exception as e:
            logger.debug(f"[persona] registry/pending init failed: {e}")

        logger.info("Bot is ready and listening for messages.")

    async def _process_pending_interactions(self):
        """Catch up on messages that were aimed at THIS persona while it was
        offline. Two sources:
        1. pending — mentions/replies/name-drops RECORDED live by whichever
           persona was active when they arrived (data/pending/<pid>.json).
        2. offline-window scan — messages nobody could record because the
           whole process was down; found via the channel read-state
           (unread-mention badges) + our designated channels.
        Replays go straight to _handle_reply — they were already approved
        when recorded (or matched a mention/reply-to-us filter), and the
        _should_respond gate would drop them as 'addressed-to-other-user'
        since the mention/reference points at a DIFFERENT persona id."""
        from .persona import runtime as prt
        try:
            await asyncio.sleep(8)   # let the connection settle
            fresh = prt.fresh_pending(self.persona.id)
            stale = prt.stale_pending(self.persona.id)
            if not fresh and not stale:
                await self._offline_window_scan(set())
                return
            # Old ones are silently retired — replying hours later is weird.
            prt.mark_pending_handled(self.persona.id,
                                     [it["message_id"] for it in stale])
            handled_ids = {it["message_id"] for it in fresh + stale}
            # Per-channel cap — never dump a backlog
            by_channel = {}
            for it in fresh:
                by_channel.setdefault(it["channel_id"], []).append(it)
            for ch, items in by_channel.items():
                for it in items[-prt.pending_reply_cap():]:
                    try:
                        channel = self.get_channel(it["channel_id"])
                        if channel is None:
                            continue
                        msg = await channel.fetch_message(it["message_id"])
                        if msg is None or self.is_closed():
                            continue
                        self._mark_msg_processed(msg.id)   # never re-enter
                        await self._reply_locked(msg, str(it["channel_id"]))
                        prt.mark_pending_handled(self.persona.id,
                                                 [it["message_id"]])
                        await asyncio.sleep(random.uniform(4, 10))
                    except Exception as e:
                        logger.debug(f"[persona] pending {it['message_id']} skipped: {e}")
            logger.info(f"[persona] pending catch-up done ({len(fresh)} fresh, {len(stale)} stale)")
            await self._offline_window_scan(handled_ids)
        except Exception as e:
            logger.debug(f"[persona] pending processing failed: {e}")

    async def _offline_window_scan(self, handled_ids: set):
        """Catch up on pings/replies that arrived while the WHOLE process was
        offline — nobody was alive to record them into pending.

        Signals scanned (bounded, cheap):
          - channels with an unread-mention badge (Discord's read_state) —
            pings sent while offline still raise it;
          - our designated engagement channels — replies to our messages
            don't raise a mention badge;
          - channels that held pending items.

        A message only counts if it mentions us or replies to one of our
        messages AND we haven't said anything newer in that channel (we
        weren't there to see it). Cap: newest-per-author, ~45min window."""
        from .persona import runtime as prt
        try:
            my_id = self.user.id
            sibling_ids = set(prt.own_user_ids()) - {my_id}
            now_ts = time.time()
            floor_ts = now_ts - 2700   # ~45min — older pings read as stale

            # ── Collect candidate channels ────────────────────────────────
            channels: dict[int, object] = {}
            for guild in self.guilds:
                for tc in guild.text_channels:
                    try:
                        if getattr(tc, "mention_count", 0) > 0:
                            channels[tc.id] = tc
                    except Exception:
                        continue
            for cid in getattr(self, "_engage_channel_ids", ()):
                tc = self.get_channel(int(cid))
                if tc is not None:
                    channels[int(cid)] = tc
            answered = 0
            for ch in channels.values():
                if answered >= 3 or self.is_closed():
                    break
                try:
                    # Window: since last ack (or 45min floor, whichever is later)
                    from datetime import datetime as _dt, timezone as _tz
                    after_dt = None
                    try:
                        last_ack = getattr(ch.read_state, "last_acked_id", None)
                        if last_ack:
                            after_dt = discord.utils.snowflake_time(last_ack)
                    except Exception:
                        pass
                    floor_dt = _dt.fromtimestamp(floor_ts, tz=_tz.utc)
                    if after_dt is None or after_dt < floor_dt:
                        after_dt = floor_dt

                    msgs = [m async for m in ch.history(limit=40, after=after_dt)]
                    if not msgs:
                        continue
                    my_ids = {m.id for m in msgs if m.author.id == my_id}
                    my_latest = max(
                        (m.created_at for m in msgs if m.author.id == my_id),
                        default=None)

                    seen_auth = set()
                    for m in msgs:   # history yields newest → oldest
                        if answered >= 3 or self.is_closed():
                            break
                        if m.author.bot or m.author.id == my_id:
                            continue
                        if m.author.id in sibling_ids or m.id in handled_ids:
                            continue
                        if self._is_msg_processed(m.id):
                            continue
                        if my_latest and m.created_at <= my_latest:
                            continue   # I already spoke after it — was seen
                        if m.author.id in seen_auth:
                            continue
                        # Direct mention?
                        hit = any(getattr(u, "id", 0) == my_id
                                  for u in m.mentions)
                        # …or a reply to one of my messages?
                        if not hit and m.reference and m.reference.message_id:
                            ref = m.reference
                            rm = getattr(ref, "resolved", None) \
                                or getattr(ref, "cached_message", None)
                            if rm is not None:
                                hit = getattr(rm.author, "id", 0) == my_id
                            elif ref.message_id in my_ids:
                                hit = True
                            else:
                                try:
                                    rm = await ch.fetch_message(ref.message_id)
                                    hit = getattr(rm.author, "id", 0) == my_id
                                except Exception:
                                    hit = False
                        if not hit:
                            continue
                        seen_auth.add(m.author.id)
                        self._mark_msg_processed(m.id)
                        logger.info(
                            f"[catchup] answering {m.author.name}'s "
                            f"offline-window message in #{ch.name}: "
                            f"'{(m.content or '')[:50]}'")
                        await self._reply_locked(m, str(ch.id))
                        answered += 1
                        await asyncio.sleep(random.uniform(4, 9))
                except Exception as e:
                    logger.debug(f"[catchup] scan failed in "
                                 f"#{getattr(ch, 'name', '?')}: {e}")
            if answered:
                logger.info(f"[catchup] answered {answered} offline-window "
                            f"message(s)")
        except Exception as e:
            logger.debug(f"[catchup] offline scan failed: {e}")

    async def _deferred_replies_loop(self):
        """Answer directed messages that were dropped on the daily cap once
        the counter has room again — the user gets a real reply later
        instead of silence. One per channel per wake, natural pacing."""
        from .persona import runtime as prt
        await asyncio.sleep(120)   # settle after connect
        while not self.is_closed():
            try:
                items = prt.deferred_for(self.persona.id)
                if items:
                    done_ch = set()
                    for it in items:
                        ch_id = str(it["channel_id"])
                        if ch_id in done_ch or not self.can_send(ch_id):
                            continue
                        # Sleep-deferred pings wait out the night — don't
                        # replay (and re-defer) while the persona still sleeps.
                        if (it.get("reason") == "asleep"
                                and sleep_schedule.is_asleep(self.persona.id)):
                            continue
                        try:
                            channel = self.get_channel(it["channel_id"])
                            if channel is None:
                                continue
                            msg = await channel.fetch_message(it["message_id"])
                            # Remove BEFORE replying — a fetch/process failure
                            # must not wedge the item forever (one-shot).
                            prt.remove_deferred(self.persona.id, it["message_id"])
                            done_ch.add(ch_id)
                            # Too old to answer naturally — replying to a
                            # >45min-old message reads as a bot catching up.
                            # Sleep-deferred messages get a morning window:
                            # "just saw this" at 9am for a 2am ping is exactly
                            # what a real person sends.
                            _max_age = (10 * 3600 if it.get("reason") == "asleep"
                                        else 2700)
                            age_s = time.time() - msg.created_at.timestamp()
                            if age_s > _max_age:
                                logger.info(
                                    f"[deferred] dropped stale message from "
                                    f"{it.get('author_name', '?')} ({int(age_s // 60)}m old)")
                                continue
                            await asyncio.sleep(random.uniform(3, 8))
                            # Reply through the send lock, NOT a full
                            # _on_message_impl replay: the message was
                            # already vetted when it was deferred, and the
                            # gate would silently drop it the second time
                            # (occasional-silence, cooldown, dedup).
                            await self._reply_locked(msg, ch_id)
                            logger.info(
                                f"[deferred] answered {it['author_name']}'s "
                                f"queued message in #{channel.name}")
                        except Exception as e:
                            logger.debug(f"[deferred] {it.get('message_id')} skipped: {e}")
            except Exception as e:
                logger.debug(f"Deferred loop error: {e}")
            await asyncio.sleep(90)

    async def _status_update_loop(self):
        """Periodically update Discord status and bio."""
        await asyncio.sleep(60)  # Wait 1 min before first update
        while True:
            try:
                # Update status based on current mood
                await self.status_manager.update_status(self, self.mood_engine.current_mood)
                # Check for monthly bio update
                await self.status_manager.update_bio(self)
                # Sleep-aware presence: a person asleep doesn't show green.
                # Deep sleep goes invisible some nights, else idle; the
                # wind-down hour before bed is idle too.
                _pres = sleep_schedule.presence_for(self.persona.id)
                if _pres is None:
                    # random_offline_chance — humans dip offline for a bit
                    # mid-day. One invisible tick (~25-45min) every ~1-2 days.
                    if random.random() < _behavior("random_offline_chance", 0.02):
                        _pres = discord.Status.invisible
                if _pres is not None:
                    try:
                        await self.change_presence(status=_pres)
                    except Exception:
                        pass
            except Exception as e:
                logger.debug(f"Status update loop error: {e}")
            # Jittered ~30min — presence changes shouldn't tick like a cron.
            await asyncio.sleep(random.uniform(1500, 2700))

    async def _metrics_log_loop(self):
        """Periodically emit compact operational counters + loop-lag gauge."""
        await asyncio.sleep(120)
        while True:
            try:
                logger.info(f"[metrics] {metrics.compact_summary()}")
            except Exception as e:
                logger.debug(f"Metrics log loop error: {e}")
            started = time.time()
            await asyncio.sleep(900)
            # Sleep drift is a cheap event-loop-health signal: big positive
            # values mean heartbeats and reply timing were probably starved.
            metrics.gauge("event_loop.lag_seconds", max(0.0, time.time() - started - 900.0))

    # ── Voice conversation handlers ────────────────────────────────────────

    def _get_voice_history(self, guild_id: int) -> deque:
        """Get (or create) the conversation-history deque for a guild's VC."""
        if guild_id not in self.voice_history:
            self.voice_history[guild_id] = deque(maxlen=10)  # last 10 turns
        return self.voice_history[guild_id]

    def _format_voice_history(self, history: deque) -> str:
        """Render the voice conversation history as a readable back-and-forth."""
        if not history:
            return ""
        return "\n".join(f"{speaker}: {text}" for speaker, text in history)

    def _find_voice_guild_id(self, user_id: int) -> Optional[int]:
        """Find which guild's VC the given user is speaking in (with the bot)."""
        for vc in self.voice_clients:
            try:
                if vc.channel and any(m.id == user_id for m in vc.channel.members):
                    return vc.guild.id
            except Exception:
                continue
        return None

    async def _build_voice_prompt(self, user_id: int, transcript: str, hints: dict = None):
        """Shared prep for voice replies: display name, D1 memory lookup
        (capped so a slow remote call can't stall a live turn), mood,
        conversation history, greeting/other-user detection, and the final
        system + user prompts. Returns (username, history, system, user)."""
        from .ai import prompts as ai_prompts
        from .ai.name_utils import resolve_call_name, clean_display_name

        user = self.get_user(user_id)
        username = user.display_name if user else f"user_{user_id}"

        loop = asyncio.get_running_loop()

        # Kick off the D1 memory lookup in a worker thread FIRST so the
        # remote query overlaps with the (instant) local prep below.
        # Returns (memory_text, real_name) — the profile comes along for
        # free so the bot can address them by their actual name, not the
        # decorated display name ("Mr. Alien" → "Alien").
        def _mem_batch():
            mt = mem.get_user_memory_text(str(user_id), username)
            try:
                rn = (mem.get_user_profile(str(user_id)) or {}).get("real_name", "")
            except Exception:
                rn = ""
            try:
                rel = relationship.describe_brief(str(user_id), owner=is_owner(user_id))
            except Exception:
                rel = ""
            return mt, rn, rel
        memory_task = loop.run_in_executor(None, _mem_batch)

        # Get current mood for tone matching
        mood = self.mood_engine.current_mood if self.mood_engine else ""

        # Build conversation history so the bot has context across turns.
        # Format BEFORE appending the new transcript — the current line is
        # already included verbatim in the prompt below, so leaving it in
        # the history block too would send it twice (bigger prompt, slower TTFT).
        guild_id = self._find_voice_guild_id(user_id)
        history = self._get_voice_history(guild_id) if guild_id else deque()
        history_text = self._format_voice_history(history)

        # Cross-modal memory: remember their recent voice lines so a later
        # text reply can reference what they said in the call
        from collections import deque as _dq
        vq = self._user_recent_voice.setdefault(user_id, _dq(maxlen=5))
        vq.append((time.time(), transcript[:200]))
        # Talking in VC counts toward the relationship too. Storage writes
        # are synchronous/debounced, so keep them off the voice hot path.
        try:
            self._spawn(self._offloop(relationship.record_message, str(user_id)))
        except Exception:
            pass

        # Detect if this is a greeting (hey, hi, yo, what's up, etc.)
        transcript_lower = transcript.lower().strip()
        greeting_words = {"hi", "hey", "hello", "yo", "sup", "hiya", "heya", "what's up", "whats up", "howdy", "morning", "evening"}
        is_greeting = any(transcript_lower == w or transcript_lower.startswith(w + " ") for w in greeting_words)

        # Get other users in the call (for the bot to be aware of multi-user context)
        other_users = ""
        others_count = 0
        if guild_id:
            for vc in self.voice_clients:
                if vc.guild.id == guild_id and vc.channel:
                    others = [clean_display_name(m.display_name) for m in vc.channel.members if not m.bot and m.id != user_id]
                    others_count = len(others)
                    if others:
                        other_users = ", ".join(others[:5])
                    break

        # Wait for the memory lookup — capped so a slow D1 can never stall
        # a live voice turn. On timeout the reply is just less personalised.
        real_name = ""
        rel_brief = ""
        try:
            user_memory, real_name, rel_brief = await asyncio.wait_for(memory_task, timeout=0.9)
        except Exception:
            user_memory = ""
            rel_brief = ""

        # What a friend would call them — learned real name wins, else a
        # cleaned display name. Feeding 'Mr. Alien' verbatim is how the bot
        # ended up saying it back every turn.
        username = resolve_call_name(
            str(user_id), username,
            profile={"real_name": real_name} if real_name else None)

        # Relationship tier — how familiar the voice persona should act
        if rel_brief:
            user_memory = (user_memory + f"\nyou and {username}: {rel_brief}").strip()

        # Record what the user just said under their call name — deduped
        # because the streaming path may call this again via the
        # non-streaming fallback
        if not history or history[-1] != (username, transcript):
            history.append((username, transcript))

        # Cross-modal context: pull what they recently TYPED in text channels
        # (last ~10min) so the voice reply can connect both
        recent_texts = ""
        texts = self._user_recent_texts.get(user_id)
        if texts:
            fresh = [t for ts, t in texts if time.time() - ts < 600]
            if fresh:
                recent_texts = " / ".join(f'"{t}"' for t in fresh[-3:])

        # Side-talk: with 2+ other humans in the call and no name mention,
        # this utterance may be aimed at the group, not the bot — the prompt
        # lets the model react briefly or stay quiet instead of answering
        # every overheard line.
        my_names = {self.user.display_name.lower(), self.user.name.lower(),
                    self.persona.name.lower()}
        import re as _re
        named = any(n and _re.search(rf"\b{_re.escape(n)}\b", transcript_lower)
                    for n in my_names)
        maybe_side_talk = others_count >= 2 and not named and not is_greeting

        # Build prompts using the dedicated voice system + builder
        system_prompt = ai_prompts.VOICE_REPLY_SYSTEM
        user_prompt = ai_prompts.build_voice_reply_prompt(
            username=username,
            transcript=transcript,
            user_memory=user_memory,
            conversation_history=history_text,
            mood=mood,
            is_greeting=is_greeting,
            other_users=other_users,
            extra_directive=(hints or {}).get("directive", ""),
            recent_texts=recent_texts,
            maybe_side_talk=maybe_side_talk,
        )
        return username, history, system_prompt, user_prompt

    async def _stream_voice_transcript(self, user_id: int, transcript: str, hints: dict = None):
        """Async generator: yields reply text pieces as the LLM streams them.

        The pipeline consumes this directly into TTS — each completed sentence
        is pushed to Fish Audio while the model is still generating the next.
        Yields nothing if streaming can't start (caller falls back to
        _handle_voice_transcript for the full response).
        """
        try:
            username, history, system_prompt, user_prompt = await self._build_voice_prompt(user_id, transcript, hints)

            from .ai import llm
            from .ai.reply import clean_for_speech

            loop = asyncio.get_running_loop()

            # Start the stream in a worker — the sync Groq call blocks on the
            # handshake + first token, and returns None if no key could stream
            stream = await loop.run_in_executor(
                None,
                lambda: llm.call_voice_stream("voice_reply", system_prompt, user_prompt),
            )
            if stream is None:
                return

            # Bridge sync deltas (executor thread) → asyncio queue
            q: asyncio.Queue = asyncio.Queue()

            def _pump():
                try:
                    for piece in stream:
                        loop.call_soon_threadsafe(q.put_nowait, piece)
                finally:
                    loop.call_soon_threadsafe(q.put_nowait, None)

            loop.run_in_executor(None, _pump)

            pieces = []
            try:
                while True:
                    piece = await q.get()
                    if piece is None:
                        break
                    pieces.append(piece)
                    yield piece
            finally:
                # A stalled/cancelled stream still reaches listeners when its
                # partial audio played. Record whatever was generated so later
                # prompts do not omit a reply they heard; when generation
                # completes normally this is the full reply.
                full = clean_for_speech("".join(pieces))
                if full.strip():
                    history.append((self.persona.name.capitalize(), full))
                    logger.info(f"[voice] Streamed reply to {username}: {full[:80]}")
        except Exception as e:
            logger.error(f"Voice stream handler error: {e}")

    async def _handle_voice_transcript(self, user_id: int, transcript: str, hints: dict = None) -> str:
        """Called when a user's speech is transcribed in a voice channel.
        Generates an LLM response using the Groq reply system with a
        voice-optimised prompt (full words, follow-up questions, no text slang).
        Returns the response text to be spoken via TTS.

        Latency notes:
        - The D1 memory lookup is a remote REST call, so it's fired off in a
          worker thread and awaited with a hard cap — a slow lookup only means
          a less-personalised reply, and the fetch still completes in the
          background which warms the cache for the next turn.
        - Replies use llm.call_voice: gpt-oss-20b at reasoning_effort=low with
          a gpt-oss-120b fallback and a bounded key-wait so rate-limit
          saturation fails fast instead of stalling a live voice turn.
        """
        try:
            # Get the user's display name
            username, history, system_prompt, user_prompt = await self._build_voice_prompt(user_id, transcript, hints)

            from .ai import llm
            from .ai.reply import clean_for_speech

            loop = asyncio.get_running_loop()

            # call_voice: gpt-oss-20b (reasoning_effort=low) → gpt-oss-120b
            # fallback on a separate rate-limit pool, bounded wait.
            response = await loop.run_in_executor(
                None,
                lambda: llm.call_voice(
                    "voice_reply", system_prompt, user_prompt,
                    want_json=False,
                )
            )

            if not response:
                # Last resort — a key may have freed since call_voice's chain ran
                logger.warning(f"[voice] call_voice returned empty, falling back to call_smart")
                response = await loop.run_in_executor(
                    None,
                    lambda: llm.call_smart(
                        "voice_reply", system_prompt, user_prompt,
                        max_tokens=700, temperature=0.8, want_json=False,
                        max_wait_s=8,
                    )
                )

            if not response:
                logger.warning(f"[voice] LLM returned empty for transcript: '{transcript[:60]}' (all keys may be rate-limited)")
                return ""

            # Clean up any markdown / JSON wrapping / text abbreviations
            stripped = response.strip()
            if stripped.startswith("{") and "response" in stripped:
                try:
                    parsed = json.loads(stripped)
                    if isinstance(parsed, dict) and "response" in parsed:
                        response = parsed["response"]
                except Exception:
                    pass
            # Remove markdown bold/italic markers
            response = re.sub(r'\*+([^*]+)\*+', r'\1', response)
            # Collapse newlines into spaces (single spoken line)
            response = response.replace('\n', ' ').strip()
            # Expand text abbreviations into full words for natural TTS speech
            response = clean_for_speech(response)

            # If generation was cut off mid-sentence at the token cap, drop the
            # dangling fragment — TTS speaking half a word sounds broken.
            if response and response[-1] not in '.!?"\'':
                last_end = max(response.rfind('.'), response.rfind('!'), response.rfind('?'))
                if last_end > 10:
                    response = response[:last_end + 1].strip()

            if response:
                # Record our reply in the conversation history
                history.append((self.persona.name.capitalize(), response))
                logger.info(f"[voice] LLM response to {username}: {response[:80]}")
                return response
            return ""
        except Exception as e:
            logger.error(f"Voice transcript handler error: {e}")
            return ""

    async def on_voice_state_update(self, member, before, after):
        """Handle voice state changes — users joining/leaving/muting in VCs."""
        # Skip for bots
        if member.bot:
            return

        # Legacy VC manager: record speaking activity
        try:
            if before.channel or after.channel:
                self.vc_manager.record_speaking(member.guild.id, member.id)
        except Exception:
            pass

        # New voice manager: handle join/leave for pipeline cleanup
        if self.voice_manager:
            try:
                await self.voice_manager.handle_voice_state_update(
                    member, before, after, self
                )
            except Exception as e:
                logger.debug(f"Voice state update error: {e}")

    async def _memory_gc_loop(self):
        """Daily stale-memory sweep — forgets users/channels nobody has
        touched in MEMORY_MAX_AGE_DAYS (default 60). Bounds the context DB
        across time without a destructive reset: regulars keep their facts,
        one-off chatters fade naturally. Also sweeps the D1 mirror."""
        await asyncio.sleep(900)  # first sweep ~15min after ready
        while True:
            try:
                from .ai import d1_memory as _d1mem
                max_age = int(os.getenv("MEMORY_MAX_AGE_DAYS", "60"))
                user_cap = int(os.getenv("MEMORY_USER_CAP", "2000"))
                ch_cap = int(os.getenv("DISCOVERED_CHANNEL_CAP", "500"))
                loop = asyncio.get_running_loop()
                stats = await loop.run_in_executor(
                    None, lambda: _d1mem.sweep_stale_memory(
                        max_age_days=max_age, user_cap=user_cap,
                        channel_cap=ch_cap))
                j = stats.get("json", {})
                if any(j.values()):
                    logger.info(f"[memory-gc] swept stale data: {j} (d1: {stats.get('d1')})")
                else:
                    logger.debug(f"[memory-gc] sweep clean (d1: {stats.get('d1')})")
            except Exception as e:
                logger.debug(f"[memory-gc] sweep error: {e}")
            # In-memory volatile maps — a single-account install runs for
            # days, and every per-channel/per-user dict above would climb
            # forever without a sweep. Entries older than a day are dead.
            try:
                self._sweep_volatile_state()
            except Exception as e:
                logger.debug(f"[memory-gc] volatile sweep error: {e}")
            await asyncio.sleep(24 * 3600)

    def _sweep_volatile_state(self):
        """Drop stale entries from the per-channel/per-user runtime maps.

        Single-token installs run one client for days; every dict keyed by
        channel/user id grows monotonically otherwise. Anything quiet for
        24h is safe to forget — cooldowns/backoffs that old are expired
        anyway, and history deques refill on the next message."""
        now = time.time()
        swept = 0

        # channel_id -> expiry timestamp maps: expired entries are dead weight
        for d in (self.afk_until, self.backoff_until, self.sticky_until,
                  self._bot_suspicion_until):
            for k in [k for k, v in d.items() if v < now]:
                d.pop(k, None)
                swept += 1

        # channel_id -> last-activity timestamp maps: forget after 24h idle
        # (last_sent holds text not timestamps — clearing it daily only
        # weakens a day-old dup check, which is fine)
        for d in (self.last_replied, self.last_sent, self.last_activity):
            for k in [k for k, v in d.items()]:
                if isinstance(v, str) or (isinstance(v, (int, float)) and now - v > 86400):
                    d.pop(k, None)
                    swept += 1

        # Imperative cooldowns: 15s window — anything past an hour is dead
        for k in [k for k, v in self._imperative_last.items() if now - v > 3600]:
            self._imperative_last.pop(k, None)
            swept += 1

        # Conversation tracker: interactions older than 2h can't trigger
        # the 30-min follow-up window — drop them
        for ch, users in list(self.conversation_tracker.items()):
            for u in [u for u, t in users.items() if now - t > 7200]:
                users.pop(u, None)
                swept += 1
            if not users:
                self.conversation_tracker.pop(ch, None)

        # Convo wind-down state — streaks/windows older than 2h are stale
        for ch, users in list(self._convo_streak.items()):
            for u in [u for u, v in users.items()
                      if now - (v[1] if isinstance(v, tuple) else v) > 7200]:
                users.pop(u, None)
                swept += 1
            if not users:
                self._convo_streak.pop(ch, None)
        for ch, users in list(self._wrap_quiet.items()):
            for u in [u for u, t in users.items() if t < now]:
                users.pop(u, None)
                swept += 1
            if not users:
                self._wrap_quiet.pop(ch, None)
        # The f"{ch}#hits" pseudo-keys share the dict — their values are
        # COUNTERS not timestamps, so age them off their parent map: a hits
        # entry for a user whose quiet window already expired is dead.
        for k in [k for k in self._wrap_quiet if str(k).endswith("#hits")]:
            base = self._wrap_quiet.get(str(k)[:-5], {})
            users = self._wrap_quiet[k]
            if isinstance(users, dict):
                for u in [u for u in users if u not in base]:
                    users.pop(u, None)
                if not users:
                    self._wrap_quiet.pop(k, None)

        # Cross-modal per-user deques — drop empties / entries >2h
        for d in (self._user_recent_texts, self._user_recent_voice):
            for u in list(d.keys()):
                q = d[u]
                while q and now - q[0][0] > 7200:
                    q.popleft()
                if not q:
                    d.pop(u, None)
                    swept += 1

        # History cache: bound the CHANNEL count, not the deque — a deque
        # per channel stays, but channels silent for days get evicted
        for k in list(self.history_cache.keys()):
            last = self.last_activity.get(k, 0)
            if last and now - last > 86400:
                self.history_cache.pop(k, None)
                swept += 1

        if swept:
            logger.debug(f"[gc] volatile state sweep: {swept} entries dropped")

    async def _re_engagement_loop(self):
        """
        Periodically check if the bot's messages got no replies.
        If no one replied, try to re-engage by pinging users.
        """
        # Settle-in window: the re-engagement tracker is process-global, so a
        # message the PREVIOUS persona sent counts as "unanswered" — without
        # this a freshly-rotated account pings within seconds of logging in.
        await asyncio.sleep(random.uniform(420, 900))
        while True:
            try:
                # Nobody re-engages a dead chat at 4am — sleep wins.
                if sleep_schedule.is_asleep(self.persona.id):
                    await asyncio.sleep(300)
                    continue
                re_tracker = get_re_engagement_tracker()
                ping_ctrl = get_ping_controller()

                for guild in self.guilds:
                    for channel in guild.text_channels:
                        ch_id = str(channel.id)
                        if not re_tracker.needs_re_engagement(ch_id):
                            continue

                        # Check permissions
                        from .channel_scanner import can_speak_in, is_skip_channel
                        if is_skip_channel(channel.name):
                            continue
                        if not can_speak_in(channel, guild.me):
                            continue

                        # Clean stale unanswered engagement msgs BEFORE the gate —
                        # gating first while the wall is over cap returns early and
                        # the stale messages would never get cleaned
                        eng_log = get_engagement_log()
                        await eng_log.sweep_before_send(channel, self.user,
                                                        history_msgs=self.history_cache.get(ch_id))
                        # Unified gate: paused / shared send cooldown / wall full
                        if not eng_log.can_send_engagement(ch_id, last_human_ts=self.last_activity.get(ch_id, 0),
                                                           history_msgs=self.history_cache.get(ch_id),
                                                           bot_user=self.user):
                            continue

                        # Determine re-engagement action
                        action = re_tracker.get_re_engagement_action(ch_id)
                        if action == "none":
                            continue

                        # Pick the ping target FIRST — the message is then
                        # generated knowing WHO it addresses, so it never
                        # attributes facts to a user it doesn't know.
                        ping_prefix = ""
                        pinged_user = None
                        if action == "everyone":
                            ping_prefix = "@everyone "
                        elif action == "here":
                            ping_prefix = "@here "
                        elif action == "user_ping":
                            pinged_user = select_online_user(
                                guild, exclude_ids={self.user.id}, channel=channel,
                                history_msgs=self.history_cache.get(ch_id))
                            if not pinged_user:
                                continue
                            ping_prefix = f"<@{pinged_user.id}> "

                        # Generate re-engagement message (in executor to not block).
                        # Fresh topic only — a stale one fixates on dead convos.
                        loop = asyncio.get_running_loop()
                        topic = await self._offloop(mem.get_channel_topic_fresh, ch_id)
                        _recent = [
                            m.content for m in
                            list(self.history_cache.get(ch_id, ()))[-6:]
                            if m.content and m.author.id != self.user.id]
                        msg = await loop.run_in_executor(
                            None, lambda: ai_reply.generate_proactive_message(
                                topic,
                                for_user=getattr(pinged_user, "display_name", None),
                                channel_id=ch_id, recent_lines=_recent,
                                persona_id=self.persona.id)
                        )
                        if not msg or len(msg) < 3:
                            msg = random.choice([
                                "anyone there?", "yo someone talk to me",
                                "chat's dead fr", "hello?? anyone alive",
                            ])
                        msg = ping_prefix + msg
                        ok_re, why_re = output_guard.validate_outbound(
                            msg, persona_id=self.persona.id, surface="proactive")
                        if not ok_re:
                            metrics.incr("outbound.suppressed", surface="re_engage", reason=why_re[0])
                            logger.warning(
                                f"[guard] re-engagement suppressed ({','.join(why_re)}): {msg[:80]!r}")
                            continue

                        if not self.can_send(ch_id):
                            continue

                        # Atomically reserve the shared engagement slot —
                        # re-engagement races proactive/post-bump loops otherwise.
                        reservation = await eng_log.acquire_send_slot(
                            ch_id, last_human_ts=self.last_activity.get(ch_id, 0),
                            history_msgs=self.history_cache.get(ch_id),
                            bot_user=self.user)
                        if reservation is None:
                            continue

                        try:
                            # Send with typing simulation (proportional)
                            typing_dur = human_timing.typing_seconds(
                                msg, persona_id=self.persona.id)
                            async with channel.typing():
                                await asyncio.sleep(typing_dur)
                            sent = await channel.send(msg)
                            reservation.commit(sent, kind="re_engage")
                            self.record_send(ch_id)
                            # Ping cooldowns are spent only after the send
                            # lands — a lost reservation or Discord failure
                            # must not consume a ping nobody ever saw.
                            if action == "everyone":
                                await self._offloop(ping_ctrl.record_everyone_ping, ch_id)
                            elif action == "here":
                                await self._offloop(ping_ctrl.record_here_ping, ch_id)
                            elif pinged_user:
                                await self._offloop(
                                    ping_ctrl.record_user_ping, ch_id, pinged_user.id)
                                if ch_id not in self.conversation_tracker:
                                    self.conversation_tracker[ch_id] = {}
                                self.conversation_tracker[ch_id][str(pinged_user.id)] = time.time()
                            logger.info(f"Re-engagement ({action}) in #{channel.name}: {msg}")
                        finally:
                            reservation.abort()

                        # Advance the bounded ladder. The first ignored
                        # invitation gets one targeted ping; only a second full
                        # timeout may escalate once to @here, then it stops.
                        re_tracker.mark_ping_sent(ch_id)

                        # Only do one re-engagement per cycle
                        break

            except Exception as e:
                logger.debug(f"Re-engagement loop error: {e}")
            # Jittered ~5min — metronome-exact loop intervals are a tell.
            await asyncio.sleep(random.uniform(240, 420))

    async def on_guild_join(self, guild: discord.Guild):
        """Called when joining a new server — scan it."""
        logger.info(f"Joined guild '{guild.name}' — scanning...")
        self._spawn(scan_guild(guild, self.rules_cache))

    async def on_member_join(self, member):
        """Greet new members in the most active channel."""
        try:
            # Recently-joined members get a reply boost in plain-text
            # engagement — they're part of the conversation pool now
            self._recent_joins[member.id] = time.time()
            # Prune stale join markers — the map otherwise grows forever
            _rj_now = time.time()
            for _k in [k for k, t in self._recent_joins.items()
                       if _rj_now - t > 86400]:
                self._recent_joins.pop(_k, None)
            await get_welcome_system().handle_new_member(member, self)
        except Exception as e:
            logger.debug(f"Welcome system error: {e}")

    async def on_message(self, message: discord.Message):
        """Main message handler — decides whether and how to respond."""
        if getattr(self, "_torn_down", False):
            return   # post-teardown dispatch — client is dead
        try:
            await self._on_message_impl(message)
        except Exception as e:
            logger.error(f"[on_message] EXCEPTION: {e}", exc_info=True)

    async def _on_message_impl(self, message: discord.Message):
        """Actual message handler implementation (wrapped for error catching)."""
        # Always cache our own messages for history accuracy. This must feed
        # BOTH caches: prompts use msg_cache transcripts, and without our own
        # lines interleaved there the model sees only one side of the convo.
        if message.author == self.user:
            ch_id = str(message.channel.id)
            if ch_id not in self.history_cache:
                self.history_cache[ch_id] = deque(maxlen=40)
            self.history_cache[ch_id].append(message)
            self.msg_cache.add_message(
                ch_id=ch_id,
                content=message.clean_content,
                author=message.author.display_name,
                author_id=str(message.author.id),
                timestamp=message.created_at.timestamp(),
                is_bot=True,
                message_id=message.id,
            )
            self._observe_turn(message, ch_id, is_bot_side=True)
            return

        # Dedup
        if self._is_msg_processed(message.id):
            return
        self._mark_msg_processed(message.id)

        # Define ch_id early (needed by tracking systems below)
        ch_id = str(message.channel.id)

        # ── Bump-bot tracking — MUST run before is_ignorable drops
        # author.bot messages: DISBOARD & friends report bot=True, so their
        # success/cooldown embeds never reached the tracker and auto-bump
        # silently never rescheduled. handle_bump_message is a no-op for
        # non-bump-bot authors.
        if message.author.bot:
            try:
                from src.action_engine.tools.bump_manager import (
                    BUMP_BOTS, handle_bump_message)
                if message.author.id in BUMP_BOTS:
                    # Build the ctx directly — worker._ctx_for needs the
                    # engine initialised (_ensure_ready), which this hot
                    # path must not wait on. The handler only uses ctx for
                    # guild scoping + live-bot rebinding on auto-bump.
                    from src.action_engine.tools.context import ToolContext
                    from .persona.manager import get_live_client as _get_live_client
                    ctx = ToolContext(
                        bot=self,
                        guild=getattr(message, "guild", None),
                        current_channel_id=message.channel.id,
                        author_id=message.author.id,
                        bot_getter=lambda: _get_live_client() or self,
                    )
                    await handle_bump_message(ctx, message)
            except Exception as e:  # noqa: BLE001
                logger.debug(f"bump-bot tracking skipped: {e}")

        # ── Bot-suspicion tracking ────────────────────────────────────────
        # A human suspecting the account is a bot opens a 30-min low-profile
        # window in this channel: fewer ambient replies, and reply prompts
        # get the "don't defend yourself" heads-up instead of a denial.
        if not message.author.bot and is_bot_accusation(message.content):
            self._bot_suspicion_until[ch_id] = time.time() + 1800
            try:
                self._spawn(self._offloop(
                    relationship.record_suspicion, str(message.author.id)))
            except Exception:
                pass
            logger.info(f"[suspicion] bot accusation in #{message.channel} — 30min low profile")

        # ── Cross-persona pending capture ─────────────────────────────────
        # A message aimed at an OFFLINE persona (mention, reply to their
        # message, or their name in text) gets recorded for them — when that
        # persona rotates in, it picks these up and acknowledges naturally.
        try:
            from .persona import runtime as _prt
            from .persona.profiles import PROFILES as _PROFILES
            if not message.author.bot:
                others = _prt.other_persona_ids()
                hit_kind = hit_pid = None
                ref = getattr(message, "reference", None)
                ref_author = getattr(getattr(ref, "resolved", None), "author", None)
                _txt = (message.clean_content or "").lower()
                # id-based: mentions + replies to an offline persona's msgs
                for other_id, pid in others.items():
                    if any(u.id == other_id for u in message.mentions):
                        hit_kind, hit_pid = "mention", pid
                        break
                    if ref_author is not None and ref_author.id == other_id:
                        hit_kind, hit_pid = "reply", pid
                        break
                # name-based: works even before that persona's first login
                # (no registry id yet) — any offline persona's casual name
                # appearing in the message is worth recording for them.
                if hit_kind is None:
                    for pid, prof in _PROFILES.items():
                        if pid == self.persona.id:
                            continue
                        _n = prof.name
                        if _n and len(_n) >= 3 and re.search(
                                r"\b" + re.escape(_n) + r"\b", _txt):
                            hit_kind, hit_pid = "name", pid
                            break
                if hit_kind:
                    _prt.add_pending(
                        hit_pid,
                        guild_id=getattr(getattr(message, "guild", None), "id", 0),
                        channel_id=message.channel.id,
                        message_id=message.id,
                        author_id=message.author.id,
                        author_name=message.author.display_name,
                        text=message.clean_content,
                        kind=hit_kind,
                    )
        except Exception:
            pass

        # ── User behavior tracking (algorithmic) ────────────────────────────
        # Track engagement and classify message value for memory storage. User
        # accounts don't set author.bot, so every rotating persona id must be
        # excluded explicitly — otherwise Isla's messages feed Eudora's
        # "human engagement" bookkeeping and keep failed outreach alive.
        _own_ids = _own_persona_ids()
        if not message.author.bot and message.author.id not in _own_ids:
            # Cross-modal memory: remember their recent text so a voice reply
            # can reference what they typed (per-user, not per-channel)
            if message.content and message.content.strip():
                from collections import deque as _dq
                dq = self._user_recent_texts.setdefault(message.author.id, _dq(maxlen=5))
                dq.append((time.time(), message.content.strip()[:200]))

            engagement_tracker = get_engagement_tracker()
            engagement_tracker.record_message(str(message.author.id), message.content)
            try:
                self._spawn(self._offloop(
                    relationship.record_message, str(message.author.id)))
            except Exception:
                pass

            # Session streak — how long this conversation with them has been
            # running (their message count in the current burst). Feeds the
            # wind-down path: long convo + dry closer -> wrap up instead of
            # firing another follow-up question.
            try:
                _st = self._convo_streak.setdefault(ch_id, {})
                _uid = str(message.author.id)
                _prev = _st.get(_uid)
                _st[_uid] = (
                    _prev[0] + 1 if _prev and (time.time() - _prev[1]) < 2700 else 1,
                    time.time())
                # Rolling window of their last lines — the wrap threshold
                # stretches while they stay invested.
                _rc = self._convo_recent.setdefault(ch_id, {})
                _rc.setdefault(_uid, deque(maxlen=12)).append(
                    (message.content or "")[:120])
            except Exception:
                pass
            # If message is high-value, extract potential facts immediately
            # and store them off-loop (sync D1/memory writes block the loop).
            if should_store_message(message.content):
                potential_facts = extract_potential_facts(message.content)
                if potential_facts:
                    logger.debug(f"High-value msg from {message.author.name}: {potential_facts}")
                    self._spawn(self._offloop(
                        mem.update_user_memory,
                        str(message.author.id), message.author.name,
                        potential_facts))

            # ── Track unanswered questions ────────────────────────────────
            # If this message contains a question, track it so the bot can
            # answer it later (e.g., if the bot missed it and then gets mentioned).
            # Questions inside a FOREIGN thread are not room questions —
            # "you single?" flowing between two other people must not
            # resurface as something for us to answer on the next mention.
            if is_question(message.content):
                _tv = self._thread_verdict(
                    message, ch_id, self.user in message.mentions)
                if not _tv.foreign:
                    self.unanswered_tracker.record_question(
                        ch_id, message.content, message.author.display_name,
                        message.id, author_id=message.author.id
                    )

            # ── Re-engagement tracking ────────────────────────────────────
            # Record that a human replied (so we don't re-engage
            # unnecessarily) — D1-backed save must not stall the loop
            self._spawn(self._offloop(
                get_re_engagement_tracker().record_human_reply, ch_id))
            # A human spoke — engagement worked / pause lifted
            get_engagement_log().mark_interaction(ch_id)

            # ── Conversational initiative: track user engagement ──────────
            # Record message for engagement analysis off-loop — adaptive
            # profiles are debounce-persisted through shared server state and
            # must never block the gateway hot path.
            try:
                self._spawn(self._offloop(
                    get_engagement_analyzer().record_user_message,
                    str(message.author.id), message.content))
            except Exception:
                pass

            # ── Update conversation tracker ────────────────────────────────
            # If we have an active conversation with this user, refresh the
            # timestamp so the conversation window extends when they reply.
            # This keeps multi-user conversations alive simultaneously.
            ch_conversations = self.conversation_tracker.get(ch_id, {})
            user_id_str = str(message.author.id)
            if user_id_str in ch_conversations:
                # Only refresh if within the 30 min window (don't revive dead convos)
                conv_age = time.time() - ch_conversations[user_id_str]
                if conv_age < 1800:
                    ch_conversations[user_id_str] = time.time()

            # Detect new participants — users who haven't spoken in this channel recently
            # Note: Message uses __slots__ in discord.py-self 2.2.0a, so we can't set
            # arbitrary attributes on it. Use a dict keyed by message.id instead.
            try:
                cache = self.history_cache.get(ch_id, deque())
                user_msgs_in_cache = sum(1 for m in cache if str(m.author.id) == str(message.author.id) and not m.author.bot)
                active_users_count = self.msg_cache.get_active_user_count(
                    ch_id, window_minutes=10, own_ids=_own_persona_ids() or {self.user.id})
                # New participant = hasn't spoken in recent cache AND channel isn't too busy
                is_new_participant = (user_msgs_in_cache <= 1 and active_users_count < 8)
                # Returning user = absent from the recent cache but present in
                # the channel's older cached history. This is deliberately not
                # a storage read: the ambient probability hot path must stay
                # memory-only.
                is_returning_user = (
                    is_new_participant
                    and self.msg_cache.has_user_history(
                        ch_id, str(message.author.id), older_than_s=3600)
                )
                # Bounded — one entry per message id, evict oldest past 500
                if len(self._msg_flags) > 500:
                    for _k in list(self._msg_flags.keys())[:250]:
                        self._msg_flags.pop(_k, None)
                self._msg_flags[message.id] = {
                    'is_new_participant': is_new_participant,
                    'is_returning_user': is_returning_user,
                }
            except Exception:
                self._msg_flags[message.id] = {
                    'is_new_participant': False,
                    'is_returning_user': False,
                }

        # Update history cache
        if ch_id not in self.history_cache:
            try:
                hist = [m async for m in message.channel.history(limit=40)]
                self.history_cache[ch_id] = deque(reversed(hist), maxlen=40)
            except Exception:
                self.history_cache[ch_id] = deque(maxlen=40)

        if message not in self.history_cache[ch_id]:
            self.history_cache[ch_id].append(message)

        # Track activity for proactive messaging — humans only. Other bots'
        # messages (DISBOARD confirms etc.) and sibling persona accounts must
        # not reset dead-chat timers or count as `last_human_ts` for the
        # engagement gate.
        own_ids = _own_persona_ids()
        is_own_persona_msg = message.author.id in own_ids
        is_machine_msg = bool(getattr(message.author, "bot", False)) or is_own_persona_msg
        if not is_machine_msg:
            self.last_activity[ch_id] = time.time()
            if self.proactive_messenger:
                self.proactive_messenger.record_activity(message.channel.id)

        # Cache message in the TTL-based message cache (3 days / 2 months)
        self.msg_cache.add_message(
            ch_id=ch_id,
            content=message.clean_content,
            author=message.author.display_name,
            author_id=str(message.author.id),
            timestamp=message.created_at.timestamp(),
            is_bot=is_machine_msg,
            message_id=message.id,
        )

        # Structural turn feed — bots and sibling personas count as
        # bot-side observers, never as human dyad participants.
        self._observe_turn(message, ch_id, is_bot_side=is_machine_msg)

        # Periodic cleanup of expired messages (every 30 min)
        if self.msg_cache.should_cleanup():
            self.msg_cache.cleanup_expired()

        # Track engagement (activity level per channel)
        self.engagement.update_activity(ch_id)

        # Boost engagement based on message content
        mentions_bot = self.user in message.mentions
        if mentions_bot:
            self.engagement.on_mention(ch_id)
        elif message.reference is not None:
            # Check if it's a reply to us
            cache = self.history_cache.get(ch_id, deque())
            for m in cache:
                if m.id == message.reference.message_id and m.author == self.user:
                    self.engagement.on_reply_to_us(ch_id)
                    break
        elif is_greeting(message.content):
            self.engagement.on_greeting(ch_id)

        # Loneliness detection — "anyone here?", "someone talk", "I'm bored"
        # This ALWAYS triggers a response (the bot's job is to keep chat active)
        if detect_loneliness(message.content):
            self.engagement.on_loneliness_detected(ch_id)

        # Skip ignorable messages
        if is_ignorable(message):
            return

        # Determine if we should respond
        should_respond, respond_reason = self._should_respond(message)
        logger.info(f"[{message.channel}] {message.author.name}: '{message.content[:50]}' -> {respond_reason}")

        if not should_respond:
            # Low-effort ack in a sticky convo — no typed reply, but an
            # occasional emoji reaction keeps us present without spamming.
            if respond_reason == "sticky-low-content" and random.random() < 0.35:
                self._spawn(self._delayed_standalone_react(message))
            elif random.random() < 0.10:
                # Ambient react — a person mid-scroll drops an emoji on a
                # funny/relatable line without typing a reply. The tracker's
                # internal chance + cooldown keep this rare.
                self._spawn(self._delayed_standalone_react(message, ambient=True))
            # Daily-cap drop on a DIRECTED message gets queued so the user
            # still gets answered once the counter resets. Directed caps all
            # carry a prefix (mention-daily-cap, reply-daily-cap, ...) — the
            # bare "daily-cap" reason comes from the random-participation
            # gate, i.e. an ambient message that never earned a reply; those
            # must NOT be deferred (or every ambient drop queues a reply).
            # A directed ping that arrived while the persona is asleep gets
            # queued for the morning — answered naturally after "waking up"
            # instead of either replying instantly at 4am or ghosting.
            if respond_reason == "asleep-defer" and message.guild is not None:
                try:
                    from .persona import runtime as _prt
                    _prt.add_deferred(
                        self.persona.id,
                        guild_id=message.guild.id,
                        channel_id=message.channel.id,
                        message_id=message.id,
                        author_id=message.author.id,
                        author_name=message.author.display_name,
                        text=message.clean_content,
                        reason="asleep",
                    )
                    logger.debug(f"Sleep-deferred {message.author.name}'s msg for {self.persona.id}")
                except Exception:
                    pass
                return
            _is_dm = isinstance(message.channel,
                                (discord.DMChannel, discord.GroupChannel))
            _directed_cap = "daily-cap" in respond_reason and (
                respond_reason != "daily-cap" or _is_dm)
            if _directed_cap and message.guild is not None:
                try:
                    from .persona import runtime as _prt
                    _prt.add_deferred(
                        self.persona.id,
                        guild_id=message.guild.id,
                        channel_id=message.channel.id,
                        message_id=message.id,
                        author_id=message.author.id,
                        author_name=message.author.display_name,
                        text=message.clean_content,
                    )
                    logger.info(f"Deferred {message.author.name}'s msg for {self.persona.id} (daily-cap)")
                except Exception:
                    pass
            return

        # Double-send guard with message queue
        # If we're already sending in this channel, OR there are pending
        # messages from a previous batch, queue this message to maintain
        # FIFO order. Without the pending-check, a new message can jump
        # ahead of queued messages, causing out-of-order responses.
        if ch_id in self._sending_in_channel or ch_id in self._pending_messages:
            # Queue this message for processing after the current reply
            if ch_id not in self._pending_messages:
                self._pending_messages[ch_id] = deque(maxlen=5)
            q = self._pending_messages[ch_id]
            if len(q) >= q.maxlen:
                logger.info(f"Pending queue full in #{message.channel} — "
                            f"dropping {message.author.name}'s "
                            f"'{(message.content or '')[:40]}'")
            else:
                q.append(message)
            logger.debug(f"Queued message in #{message.channel} (bot is typing or pending queue) — will reply after current send")
            return
        self._sending_in_channel.add(ch_id)

        try:
            await self._handle_reply(message, ch_id)
        finally:
            self._sending_in_channel.discard(ch_id)
            # Drain in finally too — if _handle_reply raised, the queue
            # would otherwise stay non-empty forever: every later message
            # hits the pending-check and queues → channel wedged silent.
            try:
                await self._process_pending_messages(ch_id)
            except Exception as e:
                logger.warning(f"Pending drain failed in {ch_id}: {e}")
                self._pending_messages.pop(ch_id, None)

    def _reply_to_us(self, message: discord.Message, ch_id: str) -> bool:
        """True if the message is a reply-reference to one of OUR messages."""
        ref_id = getattr(getattr(message, "reference", None), "message_id", None)
        if ref_id is None:
            return False
        for m in self.history_cache.get(ch_id, deque()):
            if m.id == ref_id:
                return m.author == self.user
        return False

    # ── Addressee structure: direction extraction + turn feeding ──────────

    # Names that double as ordinary words — never treated as vocatives.
    _VOCATIVE_STOPWORDS = {
        "you", "the", "and", "for", "that", "this", "what", "how", "are",
        "not", "yes", "yeah", "lol", "haha", "okay", "bro", "man", "dude",
        "well", "sure", "nah", "yep", "nope", "cool", "nice", "true",
        "really", "wait", "look", "listen", "hey", "hello", "guys",
    }

    def _vocative_targets(self, message: discord.Message) -> Set[int]:
        """Member ids addressed by NAME in vocative position: the start of
        the message, optionally behind a greeting/discourse marker
        ("hey! mr. alien", "yo sherry", "ok bob listen").

        Mid-message names are third-person references ("did you see what
        sherry posted") and are deliberately NOT counted — treating them as
        vocatives would glue random chatter into phantom threads."""
        content = (message.content or "").strip()
        if not content or len(content) > 120:
            return set()   # long messages — names are topical, not vocative
        txt = content.lower()
        lead = re.sub(
            r"^(?:(?:hey+|hi+|hello+|yo+|sup|hiya|ok(?:ay)?|so+|well+|omg|"
            r"dude|bro|bruh|mate|man|listen|look|wait|oh+|ah+|eh|like|"
            r"actually|honestly|fr)[\s,!.~]+)+",
            "", txt)
        if not lead:
            return set()
        guild = getattr(message, "guild", None)
        members = getattr(guild, "members", None) or []
        out = set()
        for m in members:
            mid = getattr(m, "id", None)
            if mid is None or mid == message.author.id:
                continue
            names = {
                (getattr(m, "display_name", "") or "").lower(),
                (getattr(m, "name", "") or "").lower(),
            }
            for n in names:
                if len(n) < 3 or n in self._VOCATIVE_STOPWORDS:
                    continue
                if lead.startswith(n) and (
                        len(lead) == len(n)
                        or not lead[len(n)].isalnum()):
                    out.add(mid)
                    break
        return out

    def _direction_targets(self, message: discord.Message,
                           ch_id: str) -> Set[int]:
        """Who this message is explicitly directed AT: @mentions, the
        reply-button target's author, or vocative names. This is the
        directedness signal the addressee tracker runs on — the exact same
        signal a human reader uses first."""
        directed = {u.id for u in getattr(message, "mentions", []) or []}
        ref = getattr(message, "reference", None)
        if ref is not None:
            resolved = getattr(ref, "resolved", None)
            ref_author = getattr(resolved, "author", None)
            if ref_author is not None:
                directed.add(ref_author.id)
            else:
                ref_id = getattr(ref, "message_id", None)
                if ref_id is not None:
                    for m in self.history_cache.get(ch_id, deque()):
                        if m.id == ref_id:
                            directed.add(m.author.id)
                            break
        directed |= self._vocative_targets(message)
        return directed

    def _observe_turn(self, message: discord.Message, ch_id: str,
                      is_bot_side: bool) -> None:
        """Feed one message into the structural tracker. Every message in
        the channel must pass through here — human, bot, or our own — or
        the dyad picture is incomplete."""
        try:
            ts = message.created_at.timestamp() if message.created_at \
                else time.time()
            self.addressee.observe(
                ch_id,
                message.author.id,
                ts,
                directed_at=self._direction_targets(message, ch_id),
                content=message.clean_content or message.content or "",
                is_bot_side=is_bot_side,
                message_id=message.id,
            )
        except Exception as exc:  # noqa: BLE001 — never break the hot path
            logger.debug(f"[addressee] observe failed: {exc}")

    def _thread_verdict(self, message: discord.Message, ch_id: str,
                        mentions_bot: bool):
        """Resolve who this message is really for, structurally. Explicit
        invocation (mention / reply-to-us / our name anywhere) always
        escapes thread binding. Runs on every message in the hot path —
        any failure must degrade to open-floor, never kill processing."""
        from .ai.addressee import Verdict
        try:
            # self.user.id must ALWAYS count as bot-side even when the
            # persona registry hasn't published us yet (early boot,
            # rotation gap) — otherwise our own mention vocatives look
            # like foreign threads.
            own_ids = set(_own_persona_ids())
            if self.user is not None:
                own_ids.add(self.user.id)
            directed = self._direction_targets(message, ch_id)
            own_names = {
                (self.user.display_name or "").lower(),
                (self.user.name or "").lower(),
                (self.persona.name or "").lower(),
            }
            txt_low = (message.content or "").lower()
            name_invoked = any(
                len(n) >= 3 and re.search(r"\b" + re.escape(n) + r"\b", txt_low)
                for n in own_names)
            invokes = (mentions_bot
                       or bool(directed & own_ids)
                       or self._reply_to_us(message, ch_id)
                       or name_invoked)
            return self.addressee.resolve(
                ch_id,
                message.author.id,
                message.content or "",
                time.time(),
                invokes_bot=invokes,
                bot_ids=own_ids,
                exclude_mid=message.id,
            )
        except Exception as exc:  # noqa: BLE001
            logger.debug(f"[addressee] verdict failed open: {exc}")
            return Verdict("open", "error-fallback")

    def _delayed_standalone_react(self, message: discord.Message, ambient: bool = False):
        """Coroutine: react to a message we're NOT replying to, the way a
        person does — pick an emoji through the tracker (cooldowns/daily
        cap apply), then land it after a real 'saw it while scrolling'
        delay. Instant reactions are the single most readable bot tell."""
        async def _job():
            try:
                ch_id = str(message.channel.id)
                if ambient:
                    # Full decision pipeline (internal chance + cooldown)
                    rx = react_to_message(
                        message.content or "",
                        is_directed_at_bot=False,
                        is_reply_to_bot=False,
                        is_mention=False,
                        mood=self.mood_engine.current_mood,
                        channel_id=ch_id,
                        record=False,
                        persona_id=self.persona.id,
                    )
                else:
                    # Low-content ack — chance already rolled by the caller,
                    # but the cooldown/daily cap still applies.
                    if not get_tracker().can_react(ch_id):
                        return
                    rx = select_emoji(
                        message.content or "",
                        mood=self.mood_engine.current_mood,
                        channel_id=ch_id,
                        record=False,
                        persona_id=self.persona.id,
                    )
                if not rx:
                    return
                await asyncio.sleep(human_timing.standalone_react_delay(
                    len(message.content or ""),
                    mood=self.mood_engine.current_mood,
                    persona_id=self.persona.id))
                if self.is_closed() or self._is_stale_self():
                    return
                await message.add_reaction(rx)
                get_tracker().record_reaction(ch_id, rx)
                logger.debug(f"Standalone react {rx} in #{message.channel}")
            except Exception:
                pass
        return _job()

    async def _reply_locked(self, message: discord.Message, ch_id: str):
        """Send a reply under the per-channel send lock — the same path
        on_message takes. Catch-up/offline-scan sends used to call
        _handle_reply directly, so a live message arriving mid-reply ran a
        second _handle_reply concurrently → double replies and interleaved
        bursts. Overflow of the pending queue drops with a log instead of
        deque(maxlen)'s silent eviction."""
        if ch_id in self._sending_in_channel:
            q = self._pending_messages.get(ch_id)
            if q is None:
                q = self._pending_messages[ch_id] = deque(maxlen=5)
            if len(q) >= q.maxlen:
                logger.debug(f"Pending queue full in #{message.channel} — "
                             f"dropping catch-up message {message.id}")
            else:
                q.append(message)
            return
        self._sending_in_channel.add(ch_id)
        try:
            await self._handle_reply(message, ch_id)
        finally:
            self._sending_in_channel.discard(ch_id)
            try:
                await self._process_pending_messages(ch_id)
            except Exception as e:
                logger.warning(f"Pending drain failed in {ch_id}: {e}")
                self._pending_messages.pop(ch_id, None)

    async def _process_pending_messages(self, ch_id: str):
        """Process messages that were queued while the bot was typing/sending."""
        pending = self._pending_messages.get(ch_id, deque())
        while pending:
            msg = pending.popleft()
            # Only the newest message per author gets a reply — answering a
            # stale one first means an out-of-date reply plus a second reply
            # to the newer message (which still carries the full intent; the
            # skipped lines reach the reply via the same-author lookahead).
            if any(m.author.id == msg.author.id for m in pending):
                logger.info(f"Coalesced pending message from {msg.author.name}: '{msg.content[:50]}' (newer one queued)")
                continue
            # Pure acknowledgements not aimed at us don't each earn a queued
            # reply — replying to every "lol" is peak bot behavior.
            if _is_low_content(msg.content) and not self._reply_to_us(msg, ch_id):
                logger.info(f"Skipped low-content pending message from {msg.author.name}: '{msg.content[:50]}'")
                continue
            # NOTE: We do NOT re-check _should_respond here. These messages
            # were already approved when they arrived. Re-checking would
            # reject them due to cooldowns (the bot just replied, so
            # since_last < 5s), causing messages to be silently skipped.
            logger.info(f"Processing pending message from {msg.author.name}: '{msg.content[:50]}'")
            try:
                await self._handle_reply(msg, ch_id)
            except Exception as e:
                logger.warning(f"Error processing pending message: {e}")
                continue  # one bad message must not wedge the rest of the queue
        if not pending:
            self._pending_messages.pop(ch_id, None)

    def _should_respond(self, message: discord.Message) -> tuple:
        """Determine if and why we should respond to a message.

        Uses research-backed patterns from production AI bots:
        - IGNORE_NO_MENTION: Skip if message mentions other users but not us
        - First-mention check: Only treat as addressed to us if first mention is us
        - Reply-reference check: Skip if replying to another user
        - Dismissal detection: Back off if told "not talking to you" / "shut up"
        - Name detection: Lower reply chance if addressing another user by name
        """
        is_dm = isinstance(message.channel, (discord.DMChannel, discord.GroupChannel))
        ch_id = str(message.channel.id)
        now = time.time()
        txt_low = message.content.lower()

        # ── 0. Dismissal detection ─────────────────────────────────────────
        # If someone tells the bot to go away / shut up / not talk to them,
        # set a backoff timer and don't reply for 10 minutes in that channel.
        DISMISSAL_PHRASES = [
            "not talking to you", "wasn't talking to you", "wasnt talking to you",
            "i wasn't talking to you", "i wasnt talking to you",
            "shut up", "stfu", "go away", "leave me alone", "stop talking",
            "nobody asked", "who asked", "who asked you", "did i ask",
            "stop replying", "stop responding", "ignore me",
            "not for you", "wasn't for you", "wasnt for you",
            "i'm not talking to you", "im not talking to you",
            "don't talk to me", "dont talk to me",
            "bro shut up", "can you shut up", "hush",
        ]
        if any(phrase in txt_low for phrase in DISMISSAL_PHRASES):
            # Only back off if the message is directed at us (mention or reply to us)
            # or if we're in a sticky conversation (we were just talking)
            is_directed_at_us = self.user in message.mentions
            is_sticky = self.sticky_until.get(ch_id, 0) > now
            if is_directed_at_us or is_sticky:
                self.backoff_until[ch_id] = now + 600  # 10 min backoff
                # Also clear sticky — conversation is over
                self.sticky_until[ch_id] = 0
                logger.info(f"Dismissal detected in #{message.channel} — backing off for 10 min")
                return False, "dismissed-by-user"

        # ── 0.5. Backoff check ─────────────────────────────────────────────
        # If we're in a backoff period, only respond to direct mentions
        backoff_end = self.backoff_until.get(ch_id, 0)
        if backoff_end > now:
            if self.user not in message.mentions:
                return False, f"backoff ({int(backoff_end - now)}s left)"
            # Mention breaks the backoff
            self.backoff_until[ch_id] = 0
            logger.info(f"Backoff broken by mention in #{message.channel}")

        # AFK check — ambient lines ignored, but a mention or a real
        # question pulls a person back the same way it breaks wrap-quiet.
        afk_end = self.afk_until.get(ch_id, 0)
        if afk_end > now:
            is_mention = self.user in message.mentions
            if not is_mention and not is_question(txt_low):
                return False, "AFK — ignoring"
            else:
                self.afk_until[ch_id] = 0
                logger.debug(f"AFK broken by mention/question in #{message.channel}")

        # ── 1. DMs — only the owner can DM the bot ────────────────────────
        if is_dm:
            if not is_owner(str(message.author.id)):
                return False, "dm-not-owner"
            since_last = now - self.last_replied.get(ch_id, 0)
            if since_last < DM_COOLDOWN_S:
                return False, f"DM cooldown ({int(DM_COOLDOWN_S - since_last)}s left)"
            if not self.can_send(ch_id):
                return False, "daily-cap"
            return True, "DM"

        # ── 2. "Addressed to another user" check (CRITICAL) ────────────────
        # This runs BEFORE sticky and everything else. If the message is
        # clearly directed at another user, we stay out of it — even in
        # a sticky conversation. This prevents the bot from jumping into
        # conversations between other people.
        #
        # Pattern from Hermes Agent: DISCORD_IGNORE_NO_MENTION
        # If message mentions other users but NOT the bot → skip
        mentions_bot = self.user in message.mentions
        mentions_others = [u for u in message.mentions if u != self.user and not u.bot]

        if mentions_others and not mentions_bot:
            # Exception: an imperative opener makes the mentioned user the
            # OBJECT of a command to us — "ping @x in #general", "greet
            # @newbie". Those are our tasks — count them as addressed so the
            # reply path (and the action worker inside it) sees them.
            # "@sarah ping me" stays gated — mention first = addressed to her.
            if re.search(
                    r"^\s*(?:pls|plz|please|hey|yo|ok|okay|can\s+you|"
                    r"could\s+you|can\s+u|could\s+u|would\s+you|would\s+u|"
                    r"will\s+you|will\s+u|just|go|now)?\s*"
                    r"(?:ping|pings|greet|welcome|dm|dms|message|send|tag|"
                    r"invite|remind|post|use|run|tell|say|ask|check)\b",
                    txt_low):
                if not self.can_send(ch_id):
                    return False, "imperative-daily-cap"
                # Rate-limit imperatives — "ping @x" spam otherwise earns a
                # reply + a queued action every single time.
                _imp_key = f"{ch_id}:{message.author.id}"
                _last_imp = self._imperative_last.get(_imp_key, 0)
                if time.time() - _last_imp < 15:
                    return False, "imperative-cooldown"
                self._imperative_last[_imp_key] = time.time()
                return True, "imperative-with-target"
            # Message is addressed to another user, not us
            return False, "addressed-to-other-user (mention)"

        # Also check: if the message is a reply to another user (not us)
        # We can check this synchronously by looking at the reply target
        # in the cached history
        if message.reference is not None and not mentions_bot:
            # Check if the replied-to message is ours
            ref_id = message.reference.message_id
            replied_is_ours = False
            cache = self.history_cache.get(ch_id, deque())
            for m in cache:
                if m.id == ref_id:
                    replied_is_ours = (m.author == self.user)
                    break
            if not replied_is_ours:
                # The reply is to someone else, not us
                return False, "addressed-to-other-user (reply)"

        # ── 2b. Foreign-thread suppression (addressee resolution) ────────
        # Open messages inside someone else's dyadic exchange are not for
        # us — even when sticky/ambient gates below would fire. This is the
        # structural layer the explicit mention/reply checks above can't
        # cover: "how are you?" right after "hey! mr. alien", or "i'm 22
        # and you" answering a question someone else asked the sender.
        # High-confidence foreign messages are never ours. Explicit bot
        # invocation and room-broadcast frames escape binding upstream.
        thread_verdict = self._thread_verdict(message, ch_id, mentions_bot)
        if thread_verdict.tier == "high":
            return False, thread_verdict.reason()

        # ── 2c. Wrap-quiet window — we just closed out a long conversation
        # with this user, so their ambient lines stay unanswered for ~15min.
        # Direct pings, replies to our messages, and real questions still
        # land — we're winding down, not ghosting.
        # If they keep sending REAL messages (not more dry closers), they
        # weren't actually done — 2+ substantive lines break the quiet early.
        _uid = str(message.author.id)
        _wq = self._wrap_quiet.get(ch_id, {}).get(_uid, 0)
        if _wq > now:
            if not mentions_bot and message.reference is None \
                    and not is_question(txt_low):
                if _is_closing(txt_low) or _is_low_content(txt_low):
                    return False, f"wrap-quiet ({int(_wq - now)}s left)"
                _wq_hits = self._wrap_quiet.setdefault(f"{ch_id}#hits", {})
                _wq_hits[_uid] = _wq_hits.get(_uid, 0) + 1
                if _wq_hits[_uid] < 2:
                    return False, f"wrap-quiet ({int(_wq - now)}s left, re-engage {_wq_hits[_uid]}/2)"
                # Sustained re-engagement — they're still chatting, so the
                # wrap was premature: clear the window and talk normally.
                self._wrap_quiet[ch_id].pop(_uid, None)
                _wq_hits.pop(_uid, None)
                logger.debug(f"[wrap] {message.author.name} kept talking — quiet window broken early")

        # ── 2d. Sleep schedule — real people aren't chatting at 4am ────────
        # Asleep: ambient chat is ignored entirely. A direct ping only
        # occasionally earns a bleary half-awake reply — mostly it's deferred
        # and answered in the morning (the "asleep-defer" reason queues it).
        # The wind-down hour before bed stays fully responsive, just slower.
        if sleep_schedule.is_asleep(self.persona.id):
            _directed = (mentions_bot
                         or (message.reference is not None
                             and self._reply_to_us(message, ch_id)))
            if not _directed:
                return False, "asleep"
            if random.random() < sleep_schedule.sleep_reply_chance(self.persona.id):
                pass    # rare half-awake reply — continue through normal gates
            else:
                return False, "asleep-defer"

        # ── 3. Conversation stickiness ─────────────────────────────────────
        # If we recently replied in this channel, respond to messages for
        # 5 minutes — BUT only if the message isn't addressed to someone else
        # (that check already passed above for @mentions and replies).
        # We ALSO check for name mentions here (e.g. "hey daniel" without @).
        STICKY_COOLDOWN_S = 2
        sticky_end = self.sticky_until.get(ch_id, 0)
        if sticky_end > now:
            since_last = now - self.last_replied.get(ch_id, 0)
            if since_last < STICKY_COOLDOWN_S:
                # Inside a live back-and-forth, only drop pure noise — real
                # content (questions, replies to us, >3 words) always lands
                is_filler = (len(txt_low.split()) <= 3
                             and not is_question(txt_low)
                             and message.reference is None)
                if is_filler:
                    return False, f"sticky-cooldown ({int(STICKY_COOLDOWN_S - since_last)}s left)"
            if not self.can_send(ch_id):
                return False, "sticky-daily-cap"

            # Name detection: even in sticky mode, if the message addresses
            # another user by name (not us), stay silent. This prevents the
            # bot from replying to "hey daniel how are you" in a sticky convo.
            our_name = self.user.display_name.lower()
            our_username = self.user.name.lower()
            our_names_all = {our_name, our_username, self.persona.name.lower()}
            msg_has_our_name = any(n in txt_low for n in our_names_all)
            msg_has_other_name = False
            if hasattr(message.channel, 'guild') and message.channel.guild:
                # Check recent chatters in cache
                cache = self.history_cache.get(ch_id, deque())
                recent_names = set()
                for m in cache:
                    if m.author != self.user and not m.author.bot:
                        recent_names.add(m.author.display_name.lower())
                        recent_names.add(m.author.name.lower())
                # Also check guild members (cached by discord.py-self)
                try:
                    for member in message.channel.guild.members:
                        if member != self.user and not member.bot:
                            recent_names.add(member.display_name.lower())
                            recent_names.add(member.name.lower())
                except Exception:
                    pass  # Member list might not be available

                for name in recent_names:
                    # Use word boundary check to avoid partial matches
                    if len(name) >= 3 and name not in our_names_all:
                        if re.search(r'\b' + re.escape(name) + r'\b', txt_low):
                            msg_has_other_name = True
                            logger.debug(f"Name match: '{name}' found in message")
                            break

            # Also check for addressing patterns: "hey X", "talking to X",
            # "waiting for X", "do you know X" where X is a capitalized word
            if not msg_has_other_name and not msg_has_our_name:
                addressing_patterns = [
                    r'\b(hey|hi|hello|yo|sup)\s+([A-Z][a-z]{2,})\b',
                    r'\b(talking\s+to|wait(?:ing)?\s+for|looking\s+for|do\s+you\s+know|where\s+is|is\s+here)\s+([A-Z][a-z]{2,})\b',
                    r'\b([A-Z][a-z]{2,})\s+(come\s+in|come\s+on|get\s+in|join|where\s+are\s+you|you\s+there)\b',
                ]
                for pat in addressing_patterns:
                    match = re.search(pat, message.content)
                    if match:
                        # Extract the name and check it's not us
                        name_found = match.group(2) if match.lastindex >= 2 else match.group(1)
                        if name_found.lower() not in our_names_all:
                            msg_has_other_name = True
                            logger.debug(f"Addressing pattern matched: '{name_found}'")
                            break

            if msg_has_other_name and not msg_has_our_name and not mentions_bot:
                # Action requests ABOUT a person still name them — "greet
                # holly molly in general", "ping sarah" — the name is the
                # TARGET, not the addressee. Imperative messages fall
                # through so the action worker can handle them.
                if not re.search(
                        r"\b(greet|welcome|ping|pings|dm|dms|message|send|"
                        r"tell|tag|ask|say|check|give|get|find|look|kick|"
                        r"ban|timeout|move|mute|unmute|join|invite|remind)\b",
                        txt_low):
                    return False, "sticky-name-match (addressing another user)"

            # Foreign dyad: even inside our sticky window, once the sender
            # is rolling in a rapid exchange with another person their open
            # lines are part of THAT conversation. A sticky timestamp is
            # not a license to narrate someone else's back-and-forth.
            if thread_verdict.tier == "medium":
                return False, f"sticky-{thread_verdict.reason()}"

            # Check permissions
            if hasattr(message.channel, 'guild') and message.channel.guild:
                me = message.channel.guild.me
                if not can_speak_in(message.channel, me):
                    return False, "sticky-no-perms"

            # Bot-suspicion backoff — while the channel suspects a bot, half
            # of the non-question ambient replies get swallowed. Direct
            # mentions / replies-to-us are excluded here: this check runs
            # inside the sticky branch BEFORE the mention gate, so without
            # the guard a 50% roll could swallow a straight ping.
            if (self._bot_suspicion_until.get(ch_id, 0) > now
                    and not mentions_bot
                    and not self._reply_to_us(message, ch_id)
                    and not is_question(message.content)
                    and random.random() < 0.5):
                return False, "suspicion-backoff"

            # Wind-down: long convo (>= _WRAP_STREAK_MIN of their messages)
            # + a dry closer like 'hmm okay fine' -> wrap up. Without this
            # the bot fires another follow-up question at an obvious close.
            if (_is_closing(txt_low)
                    and self._convo_streak.get(ch_id, {}).get(_uid, (0, 0))[0]
                    >= self._wrap_threshold(ch_id, _uid)):
                return True, "wrap-up"

            # Low-effort acknowledgements ("lol", "fr", "ofc man") in a sticky
            # convo don't each earn a typed reply — caller may drop a reaction
            # instead. Replies to OUR messages and mentions still land.
            if (_is_low_content(message.content)
                    and not mentions_bot
                    and not self._reply_to_us(message, ch_id)):
                return False, "sticky-low-content"

            remaining = int(sticky_end - now)
            return True, f"sticky-convo ({remaining}s left)"

        # ── 4. Mentions — always respond ───────────────────────────────────
        if mentions_bot:
            if not self.can_send(ch_id):
                return False, "mention-daily-cap"
            return True, "mention"

        # ── 5. Direct reply to the bot (via reply button) ──────────────────
        # Reply button = ALWAYS respond (it's a direct response to us)
        # Extended window: respond to replies within 30 min (was 5 min)
        # For late replies (10+ min), the bot will take longer to respond
        if message.reference is not None:
            ref_id = message.reference.message_id
            replied_is_ours = False
            cache = self.history_cache.get(ch_id, deque())
            for m in cache:
                if m.id == ref_id:
                    replied_is_ours = (m.author == self.user)
                    break
            if replied_is_ours:
                since_last = now - self.last_replied.get(ch_id, 0)
                if since_last < 1800:  # Extended to 30 min (was 5 min)
                    if since_last < 15:
                        return False, f"reply-cooldown ({int(15 - since_last)}s left)"
                    if not self.can_send(ch_id):
                        return False, "reply-daily-cap"
                    if since_last > 600:
                        return True, f"reply-to-me (late: {int(since_last // 60)}m ago)"
                    return True, "reply-to-me"

        # ── 5b. Bot name mentioned (without @) — respond if contextual ─────
        # If someone says "eudora" in a message, respond — but ONLY if the
        # message has more context than just the name (avoid replying to
        # standalone name drops which looks too AI-like).
        #
        # ALGORITHM for name detection:
        # 1. Standalone name (1-2 words) → SKIP (too AI-like)
        # 2. Name + context (3+ words) → respond
        # 3. Name as part of a question → respond
        # 4. Name with punctuation like "eudora!" → respond (addressing us)
        our_name_lower = self.user.display_name.lower()
        our_username_lower = self.user.name.lower()
        # Use word boundary matching to avoid false positives
        name_patterns = [our_name_lower, our_username_lower, self.persona.name.lower()]
        name_patterns = list(set([p for p in name_patterns if len(p) >= 3]))
        for name_pat in name_patterns:
            if re.search(r'\b' + re.escape(name_pat) + r'\b', txt_low):
                # ALGORITHM: Don't reply to standalone name (just "eudora" alone)
                # — that's too AI-like. Only reply if there's additional context.
                words_in_msg = txt_low.strip().split()
                # Check for punctuation (addressing us emphatically)
                has_punct = any(c in txt_low for c in "!?,.")

                # If the message is JUST the name (1 word) with no punctuation, skip
                if len(words_in_msg) <= 1 and not has_punct:
                    return False, "name-standalone (too AI-like, skipping)"

                # 2-word messages: only respond if it's a greeting + name
                # e.g., "hey eudora" or "eudora!" or "yo eudora"
                if len(words_in_msg) == 2:
                    # Check if it's a greeting pattern
                    greetings = {"hey", "hi", "hello", "yo", "sup", "oi", "ayy", "ay", "heya"}
                    has_greeting = any(w in greetings for w in words_in_msg)
                    if not has_greeting and not has_punct:
                        return False, "name-standalone-2words (too AI-like, skipping)"

                since_last = now - self.last_replied.get(ch_id, 0)
                if since_last < 8:  # 8s cooldown for name mentions
                    return False, f"name-cooldown ({int(8 - since_last)}s left)"
                if not self.can_send(ch_id):
                    return False, "name-daily-cap"
                # occasional_silence_chance — a real person sometimes reads
                # a bare name-call and doesn't bite.
                if random.random() < _behavior("occasional_silence_chance", 0.15):
                    return False, "occasional-silence (name ping)"
                self.engagement.on_name_mentioned(ch_id)
                return True, f"name-mentioned ({name_pat})"

        # ── 5c. Personal questions — ALWAYS respond ────────────────────────
        # If someone asks about themselves ("what's my name", "what do you know
        # about me"), always respond — this tests the bot's memory.
        personal_questions = [
            "what's my name", "what is my name", "whats my name",
            "do you know my name", "who am i", "do you know me",
            "what do you know about me", "what do you remember about me",
            "my name", "remember me",
        ]
        for q in personal_questions:
            if q in txt_low:
                since_last = now - self.last_replied.get(ch_id, 0)
                if since_last < 8:
                    return False, f"personal-q-cooldown ({int(8 - since_last)}s left)"
                if not self.can_send(ch_id):
                    return False, "personal-q-daily-cap"
                self.engagement.boost(ch_id, 2.0, "personal-question")
                return True, f"personal-question ({q})"

        # ── 5d. Loneliness / seeking-chat detection — ALWAYS respond ───────
        # If someone says "anyone here?", "someone talk", "I'm bored", etc.,
        # the bot should ALWAYS respond — its job is to keep chat active.
        if detect_loneliness(txt_low):
            since_last = now - self.last_replied.get(ch_id, 0)
            if since_last < 5:  # 5s cooldown for loneliness responses
                return False, f"loneliness-cooldown ({int(5 - since_last)}s left)"
            if not self.can_send(ch_id):
                return False, "loneliness-daily-cap"
            return True, "loneliness-detected (seeking chat)"

        # ── 5e. Active conversation with this user ──────────────────────────
        # If the bot recently interacted with this specific user (pinged them,
        # replied to them, or was in a conversation with them), respond to
        # their messages — even without a mention or reply button.
        # This handles the case where the bot pings a user, they reply, but
        # the sticky conversation has expired. The bot should still talk to them.
        user_id_str = str(message.author.id)
        ch_conversations = self.conversation_tracker.get(ch_id, {})
        last_interaction = ch_conversations.get(user_id_str, 0)
        if last_interaction > 0:
            conv_age = now - last_interaction
            if conv_age < 1800:  # 30 min window
                since_last = now - self.last_replied.get(ch_id, 0)
                if since_last < 5:  # 5s cooldown
                    return False, f"conversation-cooldown ({int(5 - since_last)}s left)"
                if not self.can_send(ch_id):
                    return False, "conversation-daily-cap"
                # Check if message is addressed to someone else (don't hijack)
                if not mentions_others:
                    # A tracked past interaction doesn't override a live
                    # foreign dyad — they may have moved on to someone else.
                    if thread_verdict.tier == "medium":
                        return False, f"convo-{thread_verdict.reason()}"
                    # Same exemption as the sticky branch — a bare "lol" from
                    # a tracked user doesn't earn a typed reply no matter how
                    # recent the interaction. Replies to us still land.
                    if (_is_low_content(message.content)
                            and not self._reply_to_us(message, ch_id)):
                        return False, "sticky-low-content"
                    age_note = f"{int(conv_age // 60)}m ago" if conv_age > 60 else f"{int(conv_age)}s ago"
                    return True, f"active-conversation (user interacted {age_note})"

        # ── 6. Random server participation ─────────────────────────────────
        if hasattr(message.channel, 'guild') and message.channel.guild is not None:
            since_last = now - self.last_replied.get(ch_id, 0)
            if since_last < CHANNEL_COOLDOWN_S:
                return False, f"cooldown ({int(CHANNEL_COOLDOWN_S - since_last)}s left)"
            if not self.can_send(ch_id):
                return False, "daily-cap"

            # ── Busy channel detection ──────────────────────────────────────
            # If 5+ unique users are actively chatting (within 10 min),
            # the bot should NOT auto-step in. It only responds when called
            # (mention, name, reply, personal question, loneliness).
            # This prevents the bot from spamming in busy conversations.
            active_users = self.msg_cache.get_active_user_count(
                ch_id, window_minutes=10, own_ids=_own_persona_ids() or {self.user.id})
            if active_users >= 8:
                return False, f"busy-channel ({active_users} users active — staying silent)"

            # Check for distress signals — skip
            if any(s in txt_low for s in DISTRESS_SIGNALS):
                return False, "emotional-skip (distress)"

            # Check permissions
            me = message.channel.guild.me
            if not can_speak_in(message.channel, me):
                return False, "no-perms-or-skip-channel"

            # Greeting detection — if someone says hi/hello/heya/yo etc.,
            # always respond (regardless of message length or time of day).
            # Runs BEFORE the utility gates — a greeting is always worth
            # answering even in a channel whose topic mentions xp/levels.
            # But NOT if the greeting is followed by another user's name
            # (e.g. "hey @daniel" or "hi john" — that's for someone else)
            if is_greeting(message.content):
                # "hey bob" / "hi daniel" — a greeting followed by another
                # member's name is addressed to THEM, not us (the
                # @-mention variant already got caught upstream).
                _gtail = re.sub(
                    r"^\W*(?:hi+|hello+|hey+a?|hiya|yo+|sup|hii+)\b[\s,!.]*",
                    "", txt_low).strip()
                if _gtail:
                    _names = {
                        (m.display_name or m.name or "").lower()
                        for m in message.channel.guild.members
                        if not m.bot and m != self.user
                    }
                    _first = _gtail.split()[0] if _gtail.split() else ""
                    if _first in _names or _gtail in _names:
                        return False, "greeting-for-other-user"
                # A bare greeting flowing inside a rapid foreign exchange
                # is part of THEIR flow, not an opener for us.
                if thread_verdict.tier == "medium":
                    return False, f"greeting-{thread_verdict.reason()}"
                # occasional_silence_chance — humans don't return every
                # single greeting, especially in a busy room.
                if random.random() < _behavior("occasional_silence_chance", 0.15):
                    return False, "occasional-silence (greeting)"
                return True, "greeting-detected"

            # Check channel nature — skip random participation in utility channels
            # (rank-check, bot-commands, counting, etc.) even if the name wasn't caught
            # by is_skip_channel. Also check the channel topic for utility keywords.
            channel_nature = get_cached_nature(ch_id)
            channel_topic = getattr(message.channel, 'topic', '') or ''
            topic_lower = channel_topic.lower()
            # Tight utility-topic phrases — a chat channel that merely
            # mentions "level"/"xp" (xp-farming servers) is NOT a utility channel
            utility_topic_keywords = ["bot command", "verify yourself", "counting",
                                      "leaderboard", "rank check", "reaction role",
                                      "commands only", "bot spam"]
            is_utility_ch = (channel_nature == "utility"
                             or any(kw in topic_lower for kw in utility_topic_keywords))
            # Designated chat channels (TEXT_CHANNEL_IDS) are never utility —
            # "chat and level up!" topics shouldn't silence the main channel
            if is_utility_ch and message.channel.id in self._engage_channel_ids:
                is_utility_ch = False

            if is_utility_ch:
                # High-signal bypass — these messages deserve engagement even
                # in utility-ish channels (a channel whose topic mentions
                # "level"/"xp" can still be a real chat channel)
                msg_flags = getattr(self, '_msg_flags', {}).get(message.id, {})
                join_ts = self._recent_joins.get(message.author.id)
                bypass = (
                    msg_flags.get('is_new_participant')
                    or (join_ts and (now - join_ts) < 1800)
                    or get_engagement_log().recent_engagement(ch_id, within_s=240)
                )
                if not bypass:
                    return False, "utility-channel (skipping random participation)"

            # Skip very short messages (non-greetings)
            if len(message.content.strip()) < 4:
                return False, "too-short"

            # Bot-suspicion backoff — while the channel suspects a bot, half
            # of the non-question ambient replies get swallowed. (Direct
            # mentions / replies-to-us already returned earlier.)
            if (self._bot_suspicion_until.get(ch_id, 0) > now
                    and not is_question(message.content)
                    and random.random() < 0.5):
                return False, "suspicion-backoff"

            # Name detection: if the message contains another user's display
            # name but NOT our name, lower the reply chance significantly.
            # This catches "hey daniel what are you doing" type messages.
            our_name = self.user.display_name.lower()
            msg_has_our_name = our_name in txt_low
            msg_has_other_name = False
            if hasattr(message.channel, 'guild') and message.channel.guild:
                # Check if any member's name appears in the message
                # (lightweight check — only check recent speakers in cache)
                cache = self.history_cache.get(ch_id, deque())
                recent_names = set()
                for m in cache:
                    if m.author != self.user and not m.author.bot:
                        recent_names.add(m.author.display_name.lower())
                        recent_names.add(m.author.name.lower())
                for name in recent_names:
                    if len(name) >= 3 and name != our_name and name != self.user.name.lower():
                        # Use word boundary to avoid partial matches
                        if re.search(r'\b' + re.escape(name) + r'\b', txt_low):
                            msg_has_other_name = True
                            break

            if msg_has_other_name and not msg_has_our_name:
                # Message is about another user, not us — much lower chance
                chance = dynamic_reply_chance() * 0.15
                if random.random() < chance:
                    return True, f"random-server-name-match (chance: {chance:.0%})"
                return False, f"random-skip-other-name (chance: {chance:.0%})"

            # Ambient participation is a social decision, not a fixed random
            # rollout. Centralize the trade-offs so the policy is testable:
            # room busyness, question/substance hooks, user warmth, recent
            # engagement context, and negative feedback from ignored openers.
            time_chance = dynamic_reply_chance()
            engagement_prob = self.engagement.get_engagement_probability(ch_id)
            msg_flags = getattr(self, '_msg_flags', {}).get(message.id, {})
            is_new_participant = msg_flags.get('is_new_participant', False)
            is_returning_user = msg_flags.get('is_returning_user', False)
            join_ts = self._recent_joins.get(message.author.id)
            eng_log = get_engagement_log()
            try:
                user_level = get_engagement_analyzer().get_engagement_level(str(message.author.id))
            except Exception:
                user_level = "medium"
            chance = ambient_reply_chance(AmbientSignals(
                text=message.content,
                time_chance=time_chance,
                engagement_probability=engagement_prob,
                active_users=active_users,
                user_engagement_level=user_level,
                consecutive_engagement_fails=eng_log.consecutive_fails(ch_id),
                recent_engagement=eng_log.recent_engagement(ch_id, within_s=240),
                is_new_participant=is_new_participant,
                is_returning_user=is_returning_user,
                recently_joined=bool(join_ts and (now - join_ts) < 1800),
                mentions_other_name=msg_has_other_name,
            ))

            # Foreign-dyad damping: medium-confidence foreign messages are
            # occasionally still joined — humans do sometimes step into a
            # dyad — but rarely, and never as a reflex. High-confidence
            # foreign messages already returned upstream.
            if thread_verdict.foreign:
                chance *= 0.15

            if random.random() < chance:
                self.engagement.boost(ch_id, 0.5, "decided-to-reply")
                return True, f"random-server (chance: {chance:.0%}, engage: {engagement_prob:.0%})"
            self.engagement.on_skipped(ch_id)
            return False, f"random-skip (chance: {chance:.0%}, engage: {engagement_prob:.0%})"

        return False, "unhandled"

    @staticmethod
    def _log_task_error(fut: asyncio.Task) -> None:
        """Log exceptions from fire-and-forget asyncio tasks."""
        if fut.cancelled():
            return
        exc = fut.exception()
        if exc is not None:
            logger.error(f"Background task failed: {exc!r}", exc_info=exc)

    async def _handle_vc_join(self, message: discord.Message, user_id: str, username: str):
        """
        Algorithmically handle a VC join request:
        1. Check if the requesting user is in a VC → join that one directly
        2. If not, find all active VCs in the guild
        3. If 0 active VCs → say "no one's in vc rn"
        4. If 1 active VC → join it
        5. If 2+ active VCs → ask "which one?" (human-like validation)
        Uses the new VoiceManager (with voice receive) if available, falls back to legacy.
        """
        if not hasattr(message.channel, 'guild') or not message.channel.guild:
            await message.channel.send("can't join vc in dms bruv")
            return

        # Asleep — nobody gets pinged out of bed into a voice call at 3am.
        if sleep_schedule.is_asleep(self.persona.id):
            await message.channel.send(random.choice([
                "bruv i'm literally in bed — tomorrow?",
                "it's late, i'm half asleep rn — catch me tomorrow",
                "mate i'm asleep — i'll hop in tomorrow",
            ]))
            return

        guild = message.channel.guild
        requester = message.author

        # Step 1: Check if the requester is in a VC
        user_vc = find_user_voice_channel(guild, requester.id)
        if user_vc:
            # Already in a DIFFERENT VC → permission-ask flow: the bot says
            # it's occupied, then asks the current VC members "can I go?"
            # and listens for a yes/no in the next utterances.
            if self.voice_manager:
                current_vc_id = self.voice_manager.get_current_vc_id(guild.id)
                if current_vc_id and current_vc_id != user_vc.id:
                    pipeline = self.voice_manager._pipelines.get(guild.id)
                    if pipeline:
                        requester_name = requester.display_name or requester.name
                        req_channel = message.channel

                        async def _notify_move(accepted: bool):
                            try:
                                if accepted:
                                    await req_channel.send(f"they said yes — hopping over to {user_vc.name} 🎧")
                                else:
                                    await req_channel.send("they want me to stay — i'll catch you later innit")
                            except Exception:
                                pass

                        await message.channel.send(random.choice([
                            "i'm already in a vc — lemme ask them first",
                            "i'm in a vc rn — hold on, asking them",
                            "already in another vc — lemme check if they're cool with me hopping",
                            "i'm in a call rn — asking them if i can dip",
                            "i'm occupied in another vc — one sec, asking them",
                        ]))
                        await pipeline.request_vc_move(requester_name, user_vc, notify_cb=_notify_move)
                        return
                # Same VC → she's literally already there
                if current_vc_id == user_vc.id:
                    await message.channel.send("i'm literally already in this vc bruv 😭")
                    return
            # Not in a VC (or no voice manager) — direct join path below.
            # If she just left that VC, she may decline (equilibrium).
            if self.voice_manager and random.random() < self.voice_manager.join_decline_probability(guild.id, user_vc.id):
                await message.channel.send("i just left there innit — gimme a bit, i'll come back later")
                return
            # Join the VC the user is in
            logger.info(f"VC: Joining '{user_vc.name}' (user {username} is in it)")
            if self.voice_manager:
                loop = asyncio.get_running_loop()
                success = await self.voice_manager.join_vc(self, user_vc, loop)
                if success:
                    await message.channel.send(f"hopping in {user_vc.name} 🎧 can hear u now")
                else:
                    await message.channel.send("couldn't join the vc, something went wrong")
            else:
                response = await self.vc_manager.join_vc(
                    self, guild, user_vc, requester, message.channel
                )
                await message.channel.send(response)
            return

        # Step 2: Find all active VCs — but never count the bot's OWN vc as
        # a join target (joining the vc she's already in just fails)
        active_vcs = find_active_voice_channels(guild)
        cur_vc_id = self.voice_manager.get_current_vc_id(guild.id) if self.voice_manager else None
        if cur_vc_id:
            active_vcs = [vc for vc in active_vcs if vc[0].id != cur_vc_id]

        if len(active_vcs) == 0:
            if cur_vc_id:
                # She's already in a vc and the requester isn't in any —
                # natural reply instead of a failed join
                await message.channel.send(random.choice([
                    "i'm already in a vc — hop in yours and i'll ask if i can move",
                    "you're not in a vc rn innit — join one and ask me again",
                    "i'm already vibing in one — get in a vc and i'll swing by",
                ]))
            else:
                await message.channel.send("no one's in a vc rn innit")
            logger.info(f"VC: No joinable VCs in guild '{guild.name}' (bot_in_vc={bool(cur_vc_id)})")
            return

        if cur_vc_id:
            # She's occupied and the requester isn't in any VC — tell them
            # to hop into the target first so the permission-ask has a target
            other_names = ", ".join(f"**{ch.name}**" for ch, _ in active_vcs)
            await message.channel.send(random.choice([
                f"i'm already in a vc — if you hop in {other_names} i'll ask if i can move",
                f"join {other_names} first and i'll see about coming over",
            ]))
            return

        # "join the gaming vc" — resolve a named VC before falling back to
        # the which-one question. Without this the user names a channel and
        # still gets asked "which vc?" — the dead-end the audit flagged.
        chosen = None
        if len(active_vcs) > 1:
            _txt = (message.clean_content or "").lower()
            for vc_ch, _m in active_vcs:
                if vc_ch.name.lower() in _txt:
                    chosen = (vc_ch, _m)
                    break
            if chosen is None:
                _words = [w for w in re.findall(r"\w+", _txt) if len(w) >= 4]
                for vc_ch, _m in active_vcs:
                    if any(w in vc_ch.name.lower() for w in _words):
                        chosen = (vc_ch, _m)
                        break

        if len(active_vcs) == 1 or chosen is not None:
            # Only one active VC (or a named one resolved) — join it directly
            vc_channel, members = chosen or active_vcs[0]
            logger.info(f"VC: Joining '{vc_channel.name}' (resolved, {len(members)} members)")
            if self.voice_manager:
                loop = asyncio.get_running_loop()
                success = await self.voice_manager.join_vc(self, vc_channel, loop)
                if success:
                    await message.channel.send(f"hopping in {vc_channel.name} 🎧 can hear u now")
                else:
                    await message.channel.send("couldn't join the vc, something went wrong")
            else:
                response = await self.vc_manager.join_vc(
                    self, guild, vc_channel, requester, message.channel
                )
                await message.channel.send(response)
            return

        # Multiple active VCs — ask which one (human-like validation)
        vc_names = [f"**{ch.name}** ({len(members)} ppl)" for ch, members in active_vcs]
        vc_list = ", ".join(vc_names)
        await message.channel.send(f"which vc? there's {len(active_vcs)} active rn: {vc_list}")
        logger.info(f"VC: Asked which VC to join ({len(active_vcs)} active)")

    async def _handle_mention_request(self, message: discord.Message, target_name: str, start_chat: bool, requester_name: str):
        """
        Algorithmically handle a mention request:
        1. Find the target user in the guild by name or ID
        2. If found: mention them and optionally start a chat
        3. If multiple matches: ask for disambiguation
        4. If not found: say "can't find that user"
        """
        if not hasattr(message.channel, 'guild') or not message.channel.guild:
            await message.channel.send("can't mention people in dms bruv")
            return

        guild = message.channel.guild
        result = await self.mention_manager.handle_mention_request(
            guild, target_name, start_chat=start_chat
        )

        if result["found"] and result["mention"]:
            # Found the user — send the mention
            await message.channel.send(result["message"])
            logger.info(f"Mention: {requester_name} asked to mention '{target_name}' → {result['member'].display_name}")
        elif result["multiple_matches"]:
            # Multiple matches — ask for disambiguation
            await message.channel.send(result["message"])
            logger.info(f"Mention: multiple matches for '{target_name}' — asking for disambiguation")
        else:
            # Not found
            await message.channel.send(result["message"])
            logger.info(f"Mention: user '{target_name}' not found (requested by {requester_name})")

    # Commands that DO something (send pings, call APIs, change behavior) —
    # owner-only. A random chatter must not fire /bump, ping members, join
    # the bot to VC, or tune its speed. Memory commands (set_name, remember…)
    # only affect the speaker's own profile, so they stay open to everyone.
    _ACTION_CMDS = {
        "bump_server", "bump_with", "stop_bumping", "join_vc", "leave_vc",
        "mention_user", "mention_user_id", "start_chat", "stop_pinging",
        "ping_after_hours", "speed_up", "slow_down",
    }

    async def _handle_command(self, cmd_type: str, params: dict, message: discord.Message, ch_id: str) -> bool:
        """Handle a detected command from the user.

        This runs BEFORE the AI reply generation, so:
        - Action commands (bump, stop pinging) are executed immediately
        - Memory commands (set name, remember) store data for future use
        - The AI still generates a conversational reply acknowledging the action

        Returns True when something was actually executed/stored — callers
        use it to decide whether the "[COMMAND DETECTED — already handled]"
        transcript note is honest.
        """
        user_id = str(message.author.id)
        username = message.author.name

        # Non-owner firing an action command → don't execute, don't claim
        # it was handled. The non-owner pushback context fires downstream.
        if cmd_type in self._ACTION_CMDS and not is_owner(message.author.id):
            logger.info(f"Non-owner {username} command '{cmd_type}' ignored")
            return False

        # Owner instructions persist for prompt context — what owners asked
        # shapes later replies ("don't ping chat" stays remembered).
        if cmd_type in self._ACTION_CMDS or cmd_type == "remember":
            try:
                get_owner_tracker().record_instruction(
                    user_id, f"{cmd_type}: {(message.clean_content or '')[:100]}")
            except Exception:
                pass

        try:
            if cmd_type == "bump_server" or cmd_type == "bump_with":
                # Trigger an immediate bump batch — bump_with targets a
                # specific bot by name, bump_server bumps all of them
                if hasattr(self, 'bump_scheduler') and self.bump_scheduler:
                    target = params.get("bot_name") if cmd_type == "bump_with" else None
                    logger.info(f"Command: bumping {target or 'all bots'} (requested by {username})")
                    self._spawn(self.bump_scheduler._perform_bump_batch(target_name=target))
                else:
                    logger.warning("Bump scheduler not available for command")

            elif cmd_type == "stop_bumping":
                # Stop the automatic bump scheduler — _user_stopped survives
                # READY refires so a gateway resume doesn't resurrect it.
                if hasattr(self, 'bump_scheduler') and self.bump_scheduler:
                    self.bump_scheduler._user_stopped = True
                    self.bump_scheduler._running = False
                    logger.info(f"Command: stopped bump scheduler (requested by {username})")
                await self._offloop(mem.add_instruction, user_id, "stop bumping servers", ch_id)

            elif cmd_type == "join_vc":
                # Join a voice channel — algorithmic VC detection
                self._spawn(self._handle_vc_join(message, user_id, username))

            elif cmd_type == "leave_vc":
                # Leave the current voice channel — silently (no text
                # announcement; the disconnect itself is the acknowledgment)
                if hasattr(message.channel, 'guild') and message.channel.guild:
                    if self.voice_manager and self.voice_manager.is_in_vc(message.channel.guild.id):
                        await self.voice_manager.leave_vc(self, message.channel.guild)
                    else:
                        await self.vc_manager.leave_vc(self, message.channel.guild)
                    logger.info(f"Command: left VC (requested by {username})")

            elif cmd_type in ("mention_user", "mention_user_id", "start_chat"):
                # Mention a user by name or ID, optionally start chatting
                target_name = params.get("target") or params.get("name") or ""
                start_chat = (cmd_type == "start_chat")
                if target_name:
                    self._spawn(self._handle_mention_request(message, target_name, start_chat, username))
                else:
                    logger.warning(f"Mention command but no target extracted from: {(message.clean_content or '')[:50]}")

            elif cmd_type == "stop_pinging":
                # Store instruction to stop pinging — pings_enabled gates
                # ALL ping types (role/@here/user), not just auto-chat.
                await self._offloop(mem.add_instruction, user_id, "stop pinging chat revive role", ch_id)
                if self.proactive_messenger:
                    self.proactive_messenger.pings_enabled = False
                    logger.info("Command: chat revive pings disabled")

            elif cmd_type == "ping_after_hours":
                hours = params.get("hours", 16)
                await self._offloop(mem.add_instruction, user_id, f"only ping after {hours} hours", ch_id)
                if self.proactive_messenger:
                    # dead_chat_threshold is in SECONDS (min*60 at init)
                    self.proactive_messenger.dead_chat_threshold = hours * 3600
                    logger.info(f"Command: ping threshold set to {hours} hours")

            elif cmd_type == "set_name":
                name = params.get("name", "")
                if name:
                    # Get old name before updating (for logging)
                    old_profile = await self._offloop(mem.get_user_profile, user_id)
                    old_name = old_profile.get("real_name", "")

                    # Update profile (replaces old name automatically)
                    await self._offloop(mem.update_user_profile, user_id, username, "real_name", name)

                    # Update facts (algorithmic replacement removes old name fact)
                    await self._offloop(mem.update_user_memory, user_id, username, [f"their real name is {name}"])

                    if old_name and old_name.lower() != name.lower():
                        logger.info(f"Command: name updated '{old_name}' -> '{name}' for {username}")
                    else:
                        logger.info(f"Command: stored name '{name}' for {username}")

            elif cmd_type == "set_hobby":
                hobby = params.get("hobby", "")
                if hobby:
                    await self._offloop(mem.update_user_profile, user_id, username, "hobbies", hobby)
                    logger.info(f"Command: stored hobby '{hobby}' for {username}")

            elif cmd_type == "set_personality":
                personality = params.get("personality", "")
                if personality:
                    await self._offloop(mem.update_user_profile, user_id, username, "personality", personality)
                    logger.info(f"Command: stored personality for {username}")

            elif cmd_type == "set_location":
                location = params.get("location", "")
                if location:
                    await self._offloop(mem.update_user_memory, user_id, username, [f"from {location}"])
                    logger.info(f"Command: stored location '{location}' for {username}")

            elif cmd_type == "set_age":
                age = params.get("age") or params.get("fact") or ""
                if not age:
                    # detect_command captures the number in group(1) of the
                    # phrase match — params may carry it under either key
                    import re as _re
                    m = _re.search(r"(\d+)", message.clean_content or "")
                    age = m.group(1) if m else ""
                if age:
                    await self._offloop(mem.update_user_memory, user_id, username, [f"they're {age} years old"])
                    logger.info(f"Command: stored age {age} for {username}")

            elif cmd_type in ("recall_name", "recall_all"):
                # Recall is answered by the model using the memory context —
                # nothing to execute. Return False so no fake "handled" note
                # is injected; the reply still generates normally.
                return False

            elif cmd_type == "remember":
                fact = params.get("fact", "")
                if fact:
                    await self._offloop(mem.update_user_memory, user_id, username, [fact])
                    logger.info(f"Command: stored fact for {username}: {fact[:60]}")

            elif cmd_type == "speed_up":
                # Reduce read delays — store as a runtime preference
                self._speed_multiplier = 0.5  # 50% faster
                logger.info("Command: speed up responses")

            elif cmd_type == "slow_down":
                self._speed_multiplier = 1.5  # 50% slower
                logger.info("Command: slow down responses")

            return True
        except Exception as e:
            logger.warning(f"Command handling failed for {cmd_type}: {e}")
            return False

    async def _handle_reply(self, message: discord.Message, ch_id: str):
        """Generate and send a reply to a message."""
        # A reply task that outlived its client (persona rotation closed the
        # session mid-flight) can't send anyway — bail quietly instead of
        # logging a scary "Session is closed" ERROR.
        if self.is_closed():
            return
        is_dm = isinstance(message.channel, (discord.DMChannel, discord.GroupChannel))

        # Update mood based on message content
        self.mood_engine.maybe_drift(trigger_text=message.content)

        # ── Abuse detection — fight back if abused ────────────────────────
        # Algorithmically detect abuse and generate a response BEFORE the AI
        # This ensures fast, deterministic, in-character pushback.
        # Owner is exempt — an announcement/announcement ping must never
        # trigger a "fight back" reply at the person running the bot.
        abuse_response = None
        if not is_owner(message.author.id):
            abuse_response = self.abuse_handler.handle_abuse(message.author.id, message.content)
        if abuse_response:
            # Abuse inside a busy channel is often aimed at someone else. The
            # reply gate may have passed only because a sticky conversation is
            # open; fighting back there is both socially wrong and a bot tell.
            _ref_msg = getattr(message.reference, "resolved", None)
            _reply_to_me = (
                _ref_msg is not None
                and getattr(getattr(_ref_msg, "author", None), "id", None) == self.user.id
            )
            _convo_ts = self.conversation_tracker.get(ch_id, {}).get(str(message.author.id), 0)
            _in_convo = (time.time() - _convo_ts) < 240
            _name = (getattr(self.persona, "name", "") or "").lower()
            _name_hit = bool(
                _name and len(_name) >= 3
                and re.search(r"\b" + re.escape(_name) + r"\b",
                              (message.clean_content or "").lower())
            )
            _abuse_directed = (
                is_dm or (self.user in message.mentions) or _reply_to_me
                or _in_convo or _name_hit
            )
            if not _abuse_directed:
                logger.debug(
                    f"Abuse detected from {message.author.name} but not directed at us — staying out")
                abuse_response = None
        if abuse_response:
            # Fight back with the abuse response instead of the AI reply
            logger.info(f"Abuse detected from {message.author.name} — fighting back")
            # Read + type like a person — instant fight-back is a tell
            await asyncio.sleep(random.uniform(2.0, 5.0))
            async with message.channel.typing():
                await asyncio.sleep(human_timing.typing_seconds(
                    abuse_response, persona_id=self.persona.id))
            sent = await message.channel.send(abuse_response)
            self.last_replied[ch_id] = time.time()
            self.last_sent[ch_id] = abuse_response
            self.record_send(ch_id)
            # Mirror the normal send bookkeeping — without sticky/convo
            # windows their follow-up hits the reply gate cold and reads
            # as the bot "forgetting" it just pushed back.
            self.sticky_until[ch_id] = time.time() + 120
            _au = str(message.author.id)
            self.conversation_tracker.setdefault(ch_id, {})[_au] = time.time()
            # A defensive pushback is not an engagement invitation — it must
            # never arm the re-engagement ping ladder.
            if ch_id not in self.history_cache:
                self.history_cache[ch_id] = deque(maxlen=40)
            self.history_cache[ch_id].append(sent)
            # Update mood to annoyed
            self.mood_engine.force_mood("annoyed")
            return

        # Detect sentiment for emotional intelligence
        sentiment, sentiment_score = detect_sentiment(message.content)
        sentiment_modifier = get_sentiment_timing_modifier(sentiment)

        # Simulate read/notification delay (modulated by sentiment + speed pref)
        msg_len = len(message.content)
        speed_mult = getattr(self, '_speed_multiplier', 1.0)
        combined_modifier = sentiment_modifier * speed_mult
        # Circadian pace — the wind-down hour before bed slows a person
        # noticeably; a half-awake 3am reply is slower still.
        combined_modifier *= sleep_schedule.reply_pace_multiplier(self.persona.id)

        # ── Late message detection ──────────────────────────────────────
        # If the message is a reply to an old message (10+ min), or if the
        # bot hasn't replied in this channel for 10+ min, simulate a longer
        # "opening Discord and noticing the message" delay.
        late_delay = 0
        msg_age = time.time() - message.created_at.timestamp()
        since_last_reply = time.time() - self.last_replied.get(ch_id, 0)

        if msg_age > 600 or since_last_reply > 600:
            # Message is 10+ min old, or bot hasn't replied in 10+ min
            # Simulate "opening Discord late" — longer notification delay
            late_delay = random.uniform(3.0, 8.0)
            logger.debug(f"Late message detected (age: {int(msg_age)}s, since last reply: {int(since_last_reply)}s) — adding {late_delay:.1f}s delay")

        notif_delay = 0
        # A reply-reference to SOMEONE ELSE'S message isn't a notification
        # for us — only ping/DM/reply-to-OUR-message gets the "opening app
        # on ping" beat.
        if (self.user in message.mentions or is_dm
                or (message.reference is not None
                    and self._reply_to_us(message, ch_id))):
            notif_delay = random.uniform(2.5, 6.0) * combined_modifier  # Opening app on ping

        # Reading time scales with the message's actual length — a human
        # has to physically read a paragraph before replying (~12-16
        # chars/sec skim pace). Plus a thinking beat sized by how hard it
        # is to answer: questions/advice/math/heavy topics get a real
        # comprehension pause, banter and greetings don't.
        read_s = _read_delay_seconds(message.content)
        think_s = _think_delay_seconds(message.content)
        read_delay = (read_s + think_s) * combined_modifier

        total_delay = min(max(notif_delay + read_delay + late_delay, 0.5), 38.0)
        logger.debug(f"Simulating {total_delay:.1f}s read delay [read: {read_s:.1f}s, think: {think_s:.1f}s, sentiment: {sentiment}, speed: {speed_mult}x, late: {late_delay:.1f}s]...")
        await asyncio.sleep(total_delay)
        # The read/think delay can be tens of seconds. If rotation happened
        # while we were "reading", this account must never continue into LLM
        # work or send under stale persona context.
        if self.is_closed() or self._is_stale_self():
            return

        try:
            # Build transcript from the TTL-based message cache
            # Smart context: 4 messages + all messages from the same user
            # within the last 10 minutes (so the bot sees the full burst flow)
            transcript = self.msg_cache.get_context_text(
                ch_id, count=8, own_ids=(_own_persona_ids() or {self.user.id}))

            # Also get reactions from the discord history cache (for vibe)
            ctx_msgs = list(self.history_cache.get(ch_id, []))[-10:]
            now = time.time()
            reaction_info = ""
            for m in reversed(ctx_msgs):
                if m.reactions and m.content:
                    age = int(now - m.created_at.timestamp())
                    if age < 60:
                        time_label = f"{age}s ago"
                    elif age < 3600:
                        time_label = f"{age // 60}m ago"
                    else:
                        time_label = f"{age // 3600}h ago"
                    parts = []
                    for rx in m.reactions[:6]:
                        parts.append(f"{rx.emoji}x{rx.count}")
                    rx_str = f" [{', '.join(parts)}]"
                    label = "You" if m.author == self.user else m.author.name
                    reaction_info += f"[{time_label}] {label}: {m.clean_content}{rx_str}\n"

            # The reaction context was computed but never reached the model —
            # wire it in so the reply sees which messages are getting emoji
            # traction right now (vibe, not just text).
            if reaction_info:
                transcript = (f"[recent reactions:\n{reaction_info}]\n"
                              + transcript)

            user_id = str(message.author.id)
            username = message.author.name

            # Check for images
            image_urls = [
                a.url for a in message.attachments
                if a.content_type and a.content_type.startswith("image/")
            ]
            gif_embeds = [
                e.url for e in message.embeds
                if e.url and ("tenor.com" in e.url or "giphy.com" in e.url)
            ]

            trigger_text = message.clean_content
            if not trigger_text and image_urls:
                trigger_text = "[shared an image]"
            if gif_embeds:
                trigger_text = (trigger_text + " [sent a GIF]").strip()

            # ── Command detection ──────────────────────────────────────────
            # Check if the user is giving a command (bump, remember, etc.)
            logger.debug(f"[cmd] trigger_text='{trigger_text[:100]}'")
            cmd_type, cmd_params = detect_command(trigger_text)
            logger.info(f"[cmd] detect_command result: cmd_type={cmd_type}, params={cmd_params}")
            cmd_handled = False   # stays False when no command ran — referenced
                                  # later by the attempt-pushback note below

            # ── Friend-request asks — deterministic in-character refusal ──
            # The bot can never accept or send friend requests. Left to the
            # LLM it hallucinated "sure, already accepted" — claiming an
            # action it cannot perform. Refuse through the same human typing
            # pipeline instead, then stop (no LLM reply).
            if cmd_type == "friend_request":
                refusal = random.choice(_FRIEND_REQ_REFUSALS)
                logger.info(f"Friend-request ask from {message.author.name} — refusing in character")
                await asyncio.sleep(random.uniform(2.0, 5.0))
                if self.is_closed() or self._is_stale_self():
                    return
                async with message.channel.typing():
                    await asyncio.sleep(human_timing.typing_seconds(
                        refusal, persona_id=self.persona.id))
                sent = await message.channel.send(refusal)
                self.last_replied[ch_id] = time.time()
                self.last_sent[ch_id] = refusal
                self.record_send(ch_id)
                # Mirror the abuse-path bookkeeping so follow-ups don't hit
                # the reply gate cold.
                self.sticky_until[ch_id] = time.time() + 120
                _au = str(message.author.id)
                self.conversation_tracker.setdefault(ch_id, {})[_au] = time.time()
                if ch_id not in self.history_cache:
                    self.history_cache[ch_id] = deque(maxlen=40)
                self.history_cache[ch_id].append(sent)
                return

            # ── Social-media asks — deterministic handle consistency ──────
            # Left to the LLM, "whats ur instagram" invented a handle and a
            # "wrong" follow-up invented ANOTHER one. Handles are configured
            # per persona in the env file; the answer comes straight from
            # config — the same every time, no improvisation. Unsupported
            # platforms (reddit, twitter...) get a fixed brush-off.
            _social_ask = socials.detect_social_ask(trigger_text)
            if _social_ask:
                _platform, _supported, _plural = _social_ask
                reply_txt = socials.build_ask_reply(
                    self.persona.id, _platform, _supported, _plural)
                logger.info(f"Social ask ({_platform}) from {message.author.name} — configured answer")
                await asyncio.sleep(random.uniform(2.0, 5.0))
                if self.is_closed() or self._is_stale_self():
                    return
                async with message.channel.typing():
                    await asyncio.sleep(human_timing.typing_seconds(
                        reply_txt, persona_id=self.persona.id))
                sent = await message.channel.send(reply_txt)
                self.last_replied[ch_id] = time.time()
                self.last_sent[ch_id] = reply_txt
                self.record_send(ch_id)
                self.sticky_until[ch_id] = time.time() + 120
                _au = str(message.author.id)
                self.conversation_tracker.setdefault(ch_id, {})[_au] = time.time()
                if ch_id not in self.history_cache:
                    self.history_cache[ch_id] = deque(maxlen=40)
                self.history_cache[ch_id].append(sent)
                return

            # Fallback: check vc_manager's more comprehensive VC join detection
            if not cmd_type and detect_vc_join_request(trigger_text):
                logger.info(f"[cmd] detect_vc_join_request matched for: '{trigger_text[:80]}'")
                cmd_type = "join_vc"
                cmd_params = {}

            if cmd_type:
                cmd_handled = await self._handle_command(cmd_type, cmd_params, message, ch_id)
                # Leave commands produce no text at all — the disconnect is
                # the only acknowledgment. Skip the LLM reply path entirely
                # (otherwise [COMMAND DETECTED] generates a second message).
                if cmd_type == "leave_vc" and cmd_handled:
                    return
                if not cmd_handled:
                    cmd_type = None  # refused/no-op — don't inject a fake "handled" note

            # ── Scan recent messages for unexecuted commands ────────────────
            # When the bot is mentioned, check if there were commands in recent
            # messages that the bot missed (e.g., "ping Mr. Alien" sent before
            # the bot was mentioned). This handles the case where the user sends
            # a command as a separate message and then mentions the bot.
            if not cmd_type and (self.user in message.mentions or is_dm):
                cache_msgs = list(self.history_cache.get(ch_id, []))[-5:]
                for recent_msg in reversed(cache_msgs):
                    # Skip bot's own messages and the current message
                    if recent_msg.author == self.user or recent_msg.id == message.id:
                        continue
                    # Only check messages from the same user in the last 2 minutes
                    age = time.time() - recent_msg.created_at.timestamp()
                    if age > 120:
                        continue
                    if recent_msg.author != message.author:
                        continue
                    # Check if this recent message contains a command
                    recent_cmd, recent_params = detect_command(recent_msg.content)
                    if recent_cmd and recent_cmd in ("mention_user", "mention_user_id", "join_vc", "leave_vc", "start_chat"):
                        logger.info(f"Found unexecuted command '{recent_cmd}' in recent message: '{recent_msg.content[:50]}'")
                        if await self._handle_command(recent_cmd, recent_params, message, ch_id):
                            cmd_type = recent_cmd  # Mark as handled
                            cmd_handled = True
                        break

            # ── Outsider action worker ────────────────────────────────────
            # The native regex commands above stayed untouched. Whatever they
            # DON'T cover (send/ping X in #Y, gifs, reactions, slash cmds,
            # voice ops, ...) goes to the isolated action engine. When it
            # performs something we note it in the transcript — the normal
            # reply then acknowledges the action naturally (no "done" text).
            action_note = None
            info_facts = None
            if not cmd_type:
                try:
                    worker = get_action_worker(self)
                    classified = await worker.classify_request(
                        trigger_text, author_id=message.author.id,
                        channel_id=message.channel.id)
                    if classified and classified[0] == "exec":
                        # Reply FIRST, then the action runs in the background
                        # after a human-like delay — like a person saying
                        # "on it" and then actually doing it. Only claim it
                        # when it actually queued (a dup may be inflight).
                        if worker.queue_text_action(message, trigger_text,
                                                    classified[1]):
                            action_note = "queued"
                    elif classified and classified[0] == "info":
                        # Look it up BEFORE replying so the answer lands in
                        # the reply itself instead of an "idk".
                        info_facts = await worker.run_text_info(message, trigger_text)
                except Exception as e:
                    logger.debug(f"[actions] text handoff failed: {e}")

            # Gather context
            rules_text = ""
            if hasattr(message.channel, 'guild') and message.channel.guild:
                rules_text = await fetch_guild_rules(message.channel.guild, self.rules_cache)

            recent_replies = list(self.reply_history.get(ch_id, []))
            channel_topic, channel_style, channel_lessons = await asyncio.gather(
                self._offloop(mem.get_channel_topic, ch_id),
                self._offloop(mem.get_channel_style, ch_id),
                self._offloop(mem.get_channel_lessons, ch_id),
            )
            ch_name = getattr(message.channel, 'name', '') or ''

            # ── Channel nature analysis (24h cache, 20 msgs first, 5 msgs refresh) ──
            channel_nature = get_cached_nature(ch_id)
            if channel_nature is None and hasattr(message.channel, 'guild') and message.channel.guild:
                # Analyze in background (don't block the reply)
                self._spawn(analyze_channel_nature(message.channel))
                channel_nature = "general"  # Default while analyzing
            if channel_nature and channel_nature != "general":
                nature_summary = get_nature_summary(channel_nature)
                # Add nature to channel topic if not already there
                if nature_summary and nature_summary not in (channel_topic or ""):
                    channel_topic = nature_summary if not channel_topic else f"{channel_topic} ({nature_summary})"
            discord_topic = getattr(message.channel, 'topic', '') or ''

            # ── User memory: everything we know about this user ────────────
            user_facts_detail = await self._offloop(mem.get_all_user_facts, user_id)

            # ── Active instructions from users ─────────────────────────────
            instructions_text = await self._offloop(mem.get_instructions_text)

            # Build list of mentioned users (excluding the bot) for context
            mentioned_other_names = [
                u.display_name for u in message.mentions
                if u != self.user and not u.bot
            ]

            # Add sentiment context to the transcript for emotional intelligence
            sentiment_ctx = get_sentiment_context(sentiment, sentiment_score)
            if sentiment_ctx:
                transcript = sentiment_ctx + "\n" + transcript

            # Circadian state — a 3am half-awake reply must READ like one.
            _sleep_ctx = sleep_schedule.prompt_context(self.persona.id)
            if _sleep_ctx:
                transcript = _sleep_ctx + transcript

            # Add user memory context to transcript
            if user_facts_detail:
                transcript = f"[USER MEMORY: {user_facts_detail}]\n" + transcript

            # Relationship context — how well the bot knows this user, so the
            # persona calibrates familiarity (no teasing strangers, no
            # re-greeting close friends)
            try:
                rel_line = await self._offloop(
                    relationship.describe, user_id, is_owner(message.author.id))
                if detect_loneliness(message.content) or sentiment == "sad":
                    rel_line += " they may be looking for connection — be warm, not jokey."
                if rel_line:
                    transcript = f"[your history with {username}: {rel_line}]\n" + transcript
            except Exception:
                pass

            # Activity anchor — if we already answered "wyd" recently, keep the
            # same story. A second "wyd" should get a callback ("literally just
            # said — the rig"), not a freshly invented activity.
            try:
                _wyd_answers = getattr(self, "_wyd_answers", None)
                if _wyd_answers is None:
                    _wyd_answers = {}
                    self._wyd_answers = _wyd_answers
                now_wyd = time.time()
                for _k, _v in list(_wyd_answers.items()):
                    if now_wyd - _v[1] >= 2700:
                        _wyd_answers.pop(_k, None)
                _wyd = _wyd_answers.get(ch_id)
                if _wyd:
                    transcript = (f"[you already answered 'wyd' recently IN THIS CHANNEL with: "
                                  f"\"{_wyd[0]}\" — SAME activity if they're "
                                  f"re-asking, but phrase it differently "
                                  f"('still on the wallpapers', 'same as before "
                                  f"lol') — never repeat the earlier line "
                                  f"word-for-word]\n") + transcript
            except Exception:
                pass

            # Wind-down: long conversation + a dry closer ('hmm okay fine')
            # → the reply is a closer, not another question. Then their
            # ambient lines go quiet for a while (set after send below).
            _is_wrap = False
            try:
                _streak = self._convo_streak.get(ch_id, {}).get(user_id, (0, 0))[0]
                _thresh = self._wrap_threshold(ch_id, user_id)
                if _is_closing(trigger_text or message.content) and _streak >= _thresh:
                    _is_wrap = True
                    transcript = (
                        f"[WRAP UP: this convo's been running a while "
                        f"({_streak} of their messages) and they just went dry "
                        f"— close out with a short casual ack ('yea fr', "
                        f"'anyways good chat', 'ayy'), NO question, nothing "
                        f"that re-engages]\n") + transcript
            except Exception:
                pass

            # Cross-modal context: if this user has also been talking to the
            # bot in a voice call recently, the text reply should know
            voice_lines = self._user_recent_voice.get(message.author.id)
            if voice_lines:
                fresh_voice = [t for ts, t in voice_lines if time.time() - ts < 600]
                if fresh_voice:
                    said = " / ".join(f'"{t}"' for t in fresh_voice[-3:])
                    transcript = f"[{username} also said in the voice call recently: {said}]\n" + transcript

            # ── 10-message lookahead — multi-part messages / things aimed at us ──
            # Before replying, scan the last ~10 channel messages: same-author
            # messages in the last ~3min ("im asking to u?" then "?") and any
            # message that looks directed at the bot. Prepended so the reply
            # addresses the FULL message train, not just the latest fragment.
            lookahead = []
            try:
                now_ts = time.time()
                our_names = {self.user.display_name.lower(), self.user.name.lower(), self.persona.name.lower()}
                for m in list(self.history_cache.get(ch_id, []))[-10:]:
                    if m.id == message.id or m.author == self.user or m.author.bot:
                        continue
                    age = now_ts - m.created_at.timestamp()
                    if age > 180:
                        continue
                    txt = (m.content or "").strip()
                    if not txt:
                        continue
                    # same author continuing a thought — or anyone clearly
                    # addressing the bot ("u?", "eudora ...", "@bot", "answer me")
                    same_author = m.author.id == message.author.id
                    aimed_at_us = (
                        any(f"{n} " in txt.lower() or txt.lower().endswith(n) or txt.lower() == n for n in our_names)
                        or self.user in m.mentions
                        or (same_author and "u" == txt.lower().strip("?"))
                        or (same_author and is_question(txt))
                    )
                    if same_author or aimed_at_us:
                        lookahead.append(f'{m.author.display_name}: "{txt[:120]}"')
            except Exception:
                pass
            if lookahead:
                ctx = " | ".join(lookahead[-4:])
                transcript = f"[just before this: {ctx}]\n" + transcript

            # Familiarity context — if we've already been talking to this user
            # in the last ~30min, don't let the reply re-greet them
            convo_ts = self.conversation_tracker.get(ch_id, {}).get(user_id)
            if convo_ts and (time.time() - convo_ts) < 1800:
                transcript = f"[you've already been talking with {username} — don't greet them like it's the first time]\n" + transcript

            # Add instructions context to transcript
            if instructions_text:
                transcript = f"[{instructions_text}]\n" + transcript

            # ── Owner respect system ─────────────────────────────────────────
            # If the user is an owner, add context telling the AI to respect them
            owner_context = get_owner_context(user_id, username)
            if owner_context:
                transcript = owner_context + "\n" + transcript
                # Add any stored owner instructions
                owner_instructions = get_owner_tracker().get_all_owner_instructions()
                if owner_instructions:
                    transcript = owner_instructions + "\n" + transcript
                # Record owner interaction
                get_owner_tracker().record_interaction(user_id)
            elif detect_command_attempt(trigger_text) and not cmd_handled:
                # Non-owner trying to command the bot — add pushback context.
                # Handled safe-commands (set_name/remember/etc.) are not
                # "attempts" — they ran, so no pushback note.
                non_owner_context = get_non_owner_command_context(username)
                transcript = non_owner_context + "\n" + transcript
                logger.info(f"Non-owner {username} attempted command: {trigger_text[:50]}")

            # Add command context only when the command actually executed —
            # a refused (non-owner) or no-op command must not get an
            # "already handled" note or the model claims it did something.
            if cmd_type and cmd_handled:
                transcript = f"[COMMAND DETECTED: {cmd_type} — already handled, acknowledge naturally]\n" + transcript

            # Action worker coordination: info lookups already ran (facts are
            # injected to be relayed); exec actions are queued to run after
            # the reply — so acknowledge like you accepted, not like it's done.
            if info_facts:
                transcript = (f"[LOOKED UP for them — the answer: {info_facts} — "
                              "relay it naturally, like you just checked]\n" + transcript)
            elif action_note:
                transcript = ("[ACTION QUEUED: you're about to do what they asked — "
                              "reply like you accepted and you're on it, but NEVER perform "
                              "the action in your reply (no greeting/ping/targeted message — "
                              "the worker does that in the right channel). Don't claim it's "
                              "done, don't describe mechanics]\n" + transcript)

            # ── Add unanswered questions context ────────────────────────────
            # If there are unanswered questions from recent messages, prepend them
            # so the AI knows to answer them (e.g., user asked "how old are you?"
            # but the bot missed it, then mentioned the bot)
            unanswered_note = self.unanswered_tracker.get_context_note(ch_id)
            if unanswered_note:
                transcript = unanswered_note + "\n" + transcript
                logger.info(f"Including {len(self.unanswered_tracker.get_unanswered_questions(ch_id))} unanswered question(s) in context")

            # ── Conversational initiative context ────────────────────────────
            # Add engagement analysis and follow-up encouragement
            initiative_context = get_conversational_initiative_context(
                user_id, is_answering_question=is_question(trigger_text), reply_text=""
            )
            if initiative_context:
                transcript = initiative_context + "\n" + transcript

            # Generate reply (in executor to not block event loop)
            loop = asyncio.get_running_loop()

            # Ground-truth channel/owner list when they're asking about the
            # server — kills channel-name hallucination at the source. The
            # per-channel topic lookups can hit D1, so build it off-loop.
            if message.guild and server_directory.wants_server_facts(trigger_text):
                facts = await loop.run_in_executor(
                    None, server_directory.build_server_facts, message.guild)
                transcript = facts + "\n" + transcript

            # Suspicion flag — while the channel suspects a bot, the prompt
            # gets the "don't defend yourself" heads-up
            suspicion = self._bot_suspicion_until.get(ch_id, 0) > time.time()

            ai_data = await loop.run_in_executor(
                None,
                lambda: ai_reply.generate_reply(
                    transcript, username, user_id, trigger_text or "[shared something]",
                    self.mood_engine.current_mood, recent_replies, rules_text,
                    channel_style, self.my_profile_text, channel_lessons,
                    channel_topic, ch_name, discord_topic, image_urls,
                    my_name=self.user.display_name,
                    mentioned_users=mentioned_other_names,
                    suspicion=suspicion,
                )
            )

            if not ai_data:
                logger.warning("AI returned no data — skipping")
                return
            # LLM generation is another long-flight boundary — do not apply
            # mood/status changes or sends from a rotated-out persona.
            if self.is_closed() or self._is_stale_self():
                return

            reply_text = ai_data.get("reply")
            burst_reply = ai_data.get("burst_reply")
            reaction_emoji = ai_data.get("reaction")
            new_status = ai_data.get("new_status")
            new_mood = ai_data.get("new_mood")
            search_query = ai_data.get("search_query")

            # Update mood if AI suggested a change
            if new_mood and str(new_mood).strip() in MOODS:
                self.mood_engine.set_mood(str(new_mood).strip())

            # Update status if AI suggested one. Statuses are outbound text
            # too — the same persona/leak guard applies, with a tighter cap.
            if new_status and str(new_status).strip() not in ("null", "None", ""):
                status_txt = str(new_status).strip()
                ok_status, why_status = output_guard.validate_outbound(
                    status_txt, persona_id=self.persona.id, surface="status")
                if ok_status and status_txt != self.current_status_text:
                    try:
                        await self.change_presence(activity=discord.CustomActivity(name=status_txt))
                        self.current_status_text = status_txt
                        logger.debug(f"Status -> {status_txt}")
                    except Exception as e:
                        logger.debug(f"Status change failed: {e}")
                elif not ok_status:
                    logger.debug(f"[guard] status suppressed ({','.join(why_status)}): {status_txt[:60]!r}")

            # Retry with stronger instruction if reply was null — BUT only
            # force a reply when the bot is directly addressed (mention/DM/reply
            # to the bot) or mid active-conversation with this user. NOTE:
            # reference.resolved is the referenced *Message* — comparing it to
            # self.user is always False (that bug silently dropped every
            # reply-quote addressed to the bot).
            _ref_msg = getattr(message.reference, "resolved", None)
            _reply_to_me = (
                _ref_msg is not None
                and getattr(getattr(_ref_msg, "author", None), "id", None) == self.user.id
            )
            _convo_ts = self.conversation_tracker.get(ch_id, {}).get(str(message.author.id), 0)
            _in_convo = (time.time() - _convo_ts) < 240
            is_directly_addressed = (
                is_dm or (self.user in message.mentions)
                or _reply_to_me or _in_convo
            )

            if not reply_text or str(reply_text).strip() in ("null", "None", ""):
                if is_directly_addressed:
                    # Direct address — must respond even if LLM returned null
                    logger.debug("LLM returned null for direct address, retrying with stronger instruction")
                    try:
                        retry_transcript = transcript + "\n\nIMPORTANT: You MUST provide a reply text. Do not return null or empty. Always say something."
                        retry_data = await loop.run_in_executor(
                            None,
                            lambda: ai_reply.generate_reply(
                                retry_transcript, username, user_id, trigger_text or "[shared something]",
                                self.mood_engine.current_mood, recent_replies, rules_text,
                                channel_style, self.my_profile_text, channel_lessons,
                                channel_topic, ch_name, discord_topic, image_urls,
                                my_name=self.user.display_name,
                                mentioned_users=mentioned_other_names,
                                suspicion=suspicion,
                            )
                        )
                        if retry_data and retry_data.get("reply"):
                            reply_text = retry_data.get("reply")
                            reaction_emoji = retry_data.get("reaction") or reaction_emoji
                            logger.debug(f"Retry succeeded: {str(reply_text)[:60]}")
                    except Exception as e:
                        logger.debug(f"Reply retry failed: {e}")
                else:
                    # LLM decided to stay silent for a non-directed message — respect that
                    logger.debug("LLM returned null for non-directed message — staying silent (human-like)")
                    self.engagement.on_skipped(ch_id)
                    return

            # React with emoji — use algorithmic reaction system
            # (Moved AFTER reply-text check: only react if we actually have a reply)

            # Send main reply
            if reply_text and str(reply_text).strip() not in ("null", "None", ""):
                # humanize() can inject a typo (2%) — a mutated word breaks
                # the word-run match the near-repeat check relies on, so the
                # checks below run on BOTH the raw and humanized surface.
                _pre_human = str(reply_text).strip()
                reply_text = ai_reply.humanize(_pre_human)[:2000]
                _grounded = server_directory.ground_channel_mentions(reply_text, message.guild)
                reply_text = _grounded or server_directory.NO_CHANNEL_FALLBACK

                # Dedup check — a verbatim repeat of the last reply. Ambient
                # messages can drop silently; a directly-addressed one must
                # regenerate instead of going quiet (a question met with
                # silence reads broken, not human).
                last = self.last_sent.get(ch_id, "")
                _is_dup = bool(reply_text) and (
                    ai_reply.is_duplicate(reply_text, last)
                    or ai_reply.is_duplicate(_pre_human, last))
                if _is_dup and not is_directly_addressed:
                    logger.debug(f"Skipping duplicate reply: '{reply_text[:40]}'")
                    return

                # Near-repeat check against recent replies — regenerates once
                # with an anti-repeat nudge when the reply is too similar to
                # something she just said (a verbatim repeat of the last reply
                # takes this path when the message was directly addressed).
                _recent_own = list(self.reply_history.get(ch_id, []))[-3:]
                # Turn-shape pass — the prompt forbids repeated edge-slang,
                # echoed openers and question-on-question chains but models
                # slip them anyway; fix them in code before send. Pure-question
                # chains join the regen path below.
                reply_text = ai_reply.enforce_turn_shape(reply_text, _recent_own)
                _q_chain = ai_reply.question_chain(reply_text, last)
                _thresh = 0.62 if len(reply_text.split()) <= 6 else 0.78
                if _is_dup or _q_chain or (_recent_own and any(
                        ai_reply._similarity_ratio(reply_text, prev) >= _thresh
                        or ai_reply._shares_phrase(reply_text, prev)
                        or ai_reply._similarity_ratio(_pre_human, prev) >= _thresh
                        or ai_reply._shares_phrase(_pre_human, prev)
                        for prev in _recent_own)):
                    logger.debug(f"Near-repeat reply '{reply_text[:40]}' — regenerating")
                    _nudge = ("[CRITICAL: you already said this. Reply with something "
                              "DIFFERENT — new angle, shorter, or just react vibe-wise. "
                              "Never repeat yourself.]")
                    if _q_chain:
                        _nudge += ("[Do NOT end with a question — you asked one last "
                                   "turn. React, relate, or state something instead.]")
                    try:
                        _rr = await loop.run_in_executor(
                            None,
                            lambda: ai_reply.generate_reply(
                                transcript + "\n\n" + _nudge,
                                username, user_id, trigger_text or "[shared something]",
                                self.mood_engine.current_mood, recent_replies, rules_text,
                                channel_style, self.my_profile_text, channel_lessons,
                                channel_topic, ch_name, discord_topic, image_urls,
                                my_name=self.user.display_name,
                                mentioned_users=mentioned_other_names,
                                suspicion=suspicion,
                            )
                        )
                        _cand_raw = str(_rr.get("reply") or "").strip() if _rr else ""
                        _cand = ai_reply.humanize(_cand_raw)[:2000]
                        if _cand:
                            _cand = ai_reply.enforce_turn_shape(_cand, _recent_own)
                        # Only take the regen if it actually ISN'T a repeat —
                        # verbatim or near-identical to ANY of the last 3 own
                        # replies is still parroting (checking only the last
                        # one lets a repeat of an older reply slip through).
                        _cand_repeats = _cand and any(
                            ai_reply.is_duplicate(_cand, p) or
                            ai_reply.is_duplicate(_cand_raw, p) or
                            ai_reply._similarity_ratio(_cand, p) >= 0.75 or
                            ai_reply._similarity_ratio(_cand_raw, p) >= 0.75
                            for p in _recent_own)
                        if _cand and ai_reply.question_chain(_cand, last):
                            _cand = ""
                        if _cand and _cand not in ("null", "None") and not _cand_repeats:
                            reply_text = _cand
                            _pre_human = _cand_raw
                            reaction_emoji = _rr.get("reaction") or reaction_emoji
                            _grounded = server_directory.ground_channel_mentions(reply_text, message.guild)
                            reply_text = _grounded or server_directory.NO_CHANNEL_FALLBACK
                    except Exception as e:
                        logger.debug(f"Anti-repeat retry failed: {e}")

                # Verbatim last resort — the regen attempt above either wasn't
                # needed (ambient dup already returned) or it came back a
                # repeat itself. A directed message can't stay silent AND
                # can't echo something said moments ago — a short "same
                # thing" ack is how a human handles being asked twice.
                if is_directly_addressed and (
                        ai_reply.is_duplicate(reply_text, last)
                        or ai_reply.is_duplicate(_pre_human, last)
                        or any(ai_reply._similarity_ratio(reply_text, p) >= 0.85
                               or ai_reply._similarity_ratio(_pre_human, p) >= 0.85
                               for p in _recent_own)):
                    _acks = [
                        "lol same as before", "still the same 🙃",
                        "u already asked me that", "same thing rn",
                        "like i just said 👀", "nothing new honestly",
                    ]
                    # The fallback pool can itself repeat — a consecutive
                    # "same thing rn" IS the wedge signature. Exclude what
                    # we just sent and shuffle so adjacency never matches.
                    _fresh = [a for a in _acks
                              if a != last and a not in _recent_own]
                    reply_text = random.choice(_fresh or _acks)

                # Stubborn question-chain — regen either didn't run or came
                # back interrogative anyway. A pure question on a question-
                # turn is the interrogation tell: keep the statement part,
                # or fall back to a plain reaction.
                if ai_reply.question_chain(reply_text, last):
                    _kept = ai_reply.strip_trailing_question(reply_text)
                    if len(_kept) >= 3:
                        reply_text = _kept
                    else:
                        reply_text = random.choice([
                            "hmm same tbh", "fair enough", "felt that",
                            "makes sense", "true", "real",
                        ])

                # Wrap replies can't end with a question — 'okie, what's
                # next?' after a dry closer defeats the whole wrap. Runs
                # AFTER the near-repeat retry above so regenerated text is
                # stripped too. An all-question reply becomes a plain ack.
                if _is_wrap and "?" in reply_text:
                    _kept = ai_reply.strip_trailing_question(reply_text)
                    reply_text = _kept if len(_kept) >= 3 else random.choice(
                        ["yea fr", "ayy", "for sure", "sounds good",
                         "nice one", "fair enough"])

                # Unified outbound guard — degenerate text, provider/internal
                # leaks, and deterministic persona-boundary breaks all die at
                # the same final checkpoint instead of being enforced piecemeal.
                ok_out, why_out = output_guard.validate_outbound(
                    reply_text, persona_id=self.persona.id, surface="reply")
                if not ok_out:
                    metrics.incr("outbound.suppressed", surface="reply", reason=why_out[0])
                    logger.warning(
                        f"[guard] reply suppressed ({','.join(why_out)}): {reply_text[:80]!r}")
                    return

                # React with emoji — human order is notice → react → beat →
                # type. The reaction targets an absolute offset from when
                # the triggering message arrived so it never lands
                # sub-second after their text, and typing follows after a
                # gap rather than on the same tick.
                _react_landed = False
                _react_at = human_timing.target_from(
                    message.created_at.timestamp(),
                    human_timing.reaction_delay(
                        len(trigger_text or message.content or ""),
                        directed=True,
                        mood=self.mood_engine.current_mood,
                        persona_id=self.persona.id))
                if reaction_emoji and str(reaction_emoji).strip() not in ("null", "None", ""):
                    emoji_clean = str(reaction_emoji).strip()
                    # Validate emoji
                    is_valid = (
                        re.match(r'^<a?:[a-zA-Z0-9_]+:[0-9]+>$', emoji_clean) is not None
                        or not re.search(r'[a-zA-Z()\[\]{}\\/;:,\.!?\-=_+]', emoji_clean)
                    )
                    # Per-persona policy — e.g. rowan doesn't drop hearts;
                    # swap a banned AI pick for his one dry default
                    if is_valid and not persona_emoji_ok(self.persona.id, emoji_clean):
                        emoji_clean = "💀" if self.persona.id == "rowan" else "😂"
                    if is_valid:
                        # Use algorithm to decide whether to react (cooldown, daily limit)
                        tracker = get_tracker()
                        if tracker.can_react(ch_id) and not tracker.is_recent_emoji(ch_id, emoji_clean):
                            try:
                                await asyncio.sleep(human_timing.remaining(_react_at))
                                await message.add_reaction(emoji_clean)
                                tracker.record_reaction(ch_id, emoji_clean)
                                _react_landed = True
                                logger.debug(f"Reacted (AI): {emoji_clean}")
                            except Exception as e:
                                logger.debug(f"Reaction failed: {e}")
                else:
                    # No AI reaction suggested — use our algorithm to potentially react
                    algo_emoji = react_to_message(
                        message.content,
                        is_directed_at_bot=(
                            self.user in message.mentions
                            or self._reply_to_us(message, ch_id)),
                        is_reply_to_bot=self._reply_to_us(message, ch_id),
                        is_mention=(self.user in message.mentions),
                        mood=self.mood_engine.current_mood,
                        channel_id=ch_id,
                        record=False,
                        persona_id=self.persona.id,
                    )
                    if algo_emoji:
                        try:
                            await asyncio.sleep(human_timing.remaining(_react_at))
                            await message.add_reaction(algo_emoji)
                            # Charge the cap only on a landed reaction —
                            # a failed add_reaction must not burn the slot.
                            get_tracker().record_reaction(ch_id, algo_emoji)
                            _react_landed = True
                            logger.debug(f"Reacted (algorithm): {algo_emoji}")
                        except Exception as e:
                            logger.debug(f"Algorithm reaction failed: {e}")

                # Split into burst messages for natural sending
                # Algorithmically determine message count based on conversation nature
                convo_nature = detect_conversation_nature(reply_text, trigger_text or "")
                msg_count = determine_message_count(
                    reply_text,
                    mood=self.mood_engine.current_mood,
                    is_question=convo_nature["is_question"],
                    is_story=convo_nature["is_story"],
                    is_excited=convo_nature["is_excited"],
                )
                if msg_count > 1:
                    bursts = split_into_messages(reply_text, msg_count)
                else:
                    bursts = [reply_text]

                # Self-correction simulation — a person who typos a word
                # often follows with a `*word` fix. Small per-persona chance;
                # only the corrected word travels so the send path can fire
                # the follow-up after the bursts land.
                _typo_correction = None
                if bursts:
                    try:
                        _ti = random.randrange(len(bursts))
                        bursts[_ti], _typo_correction = _typos.maybe_inject(
                            bursts[_ti], persona_id=self.persona.id)
                    except Exception:
                        _typo_correction = None

                # Decide whether to use reply (quote) or plain message.
                # Algorithmic: direct triggers (DM/mention/question) always
                # quote; plain conversational replies quote ~60% so she
                # visibly answers the specific message, plain ~40% feels casual.
                is_dm = isinstance(message.channel, (discord.DMChannel, discord.GroupChannel))
                is_mention = self.user in message.mentions
                is_direct_reply = message.reference is not None
                is_question_msg = is_question(trigger_text)
                use_reply_quote = is_dm or is_mention or is_direct_reply or is_question_msg

                if not use_reply_quote:
                    use_reply_quote = random.random() < 0.60
                elif not is_mention and not is_question_msg and random.random() < 0.20:
                    use_reply_quote = False

                # The react landed earlier — a person taps the emoji, then
                # starts composing. Same-tick react+typing reads as a script.
                if _react_landed:
                    _rx_gap = human_timing.react_to_typing_gap(
                        self.persona.id, self.mood_engine.current_mood)
                    logger.debug(f"React→typing gap {_rx_gap:.1f}s")
                    await asyncio.sleep(_rx_gap)

                # Send each burst message with natural typing delays
                for i, burst_text in enumerate(bursts):
                    if not burst_text or not burst_text.strip():
                        continue

                    # Typing simulation (proportional to message length,
                    # hesitation pauses folded in)
                    typing_dur = human_timing.typing_seconds(
                        burst_text, persona_id=self.persona.id,
                        mood=self.mood_engine.current_mood)
                    logger.debug(f"Typing {typing_dur:.1f}s [mood: {self.mood_engine.current_mood}] burst {i+1}/{len(bursts)}")
                    async with message.channel.typing():
                        await asyncio.sleep(typing_dur)

                    # Typing is the final long-flight boundary before text
                    # hits the wire — rotation here must silence the tail.
                    if self.is_closed() or self._is_stale_self():
                        return

                    try:
                        if use_reply_quote and i == 0:
                            # mention_author=True — the reply quote pings the
                            # person being answered, otherwise the reply lands
                            # silently and they never notice it. Discord's
                            # client does the same when you click reply.
                            await message.reply(burst_text, mention_author=True)
                        else:
                            await message.channel.send(burst_text)
                    except (discord.NotFound, discord.HTTPException):
                        await message.channel.send(burst_text)

                    # Natural delay between bursts (if more to send)
                    if i < len(bursts) - 1:
                        inter_delay = human_timing.inter_burst_delay(self.persona.id)
                        await asyncio.sleep(inter_delay)

                # The `*correction` follow-up — its own little message a
                # beat after the typo'd one, like a person who spotted it.
                if _typo_correction and _typos.corrects(self.persona.id):
                    try:
                        await asyncio.sleep(
                            human_timing.inter_burst_delay(self.persona.id))
                        if not (self.is_closed() or self._is_stale_self()):
                            _fix = f"*{_typo_correction}"
                            async with message.channel.typing():
                                await asyncio.sleep(human_timing.typing_seconds(
                                    _fix, persona_id=self.persona.id))
                            await message.channel.send(_fix)
                    except Exception:
                        pass

                self.last_replied[ch_id] = time.time()
                # Store the PRE-humanize text — a humanize-injected typo in
                # history would break the word-run match next turn.
                self.last_sent[ch_id] = _pre_human
                self.record_send(ch_id)
                self.engagement.on_sent(ch_id)

                # Mark THIS user's unanswered questions answered — wiping
                # the whole channel deque would drop other people's pending
                # questions we never addressed.
                self.unanswered_tracker.mark_answered(ch_id, user_id)

                # Only explicit invitations may arm re-engagement. Recording
                # every ordinary answer made "no fast reply" escalate into a
                # personal ping or @here even when nothing was asked.
                if invites_response(reply_text):
                    get_re_engagement_tracker().record_bot_message(ch_id)

                # Record bot message for engagement analysis (response timing)
                get_engagement_analyzer().record_bot_message_to_user(user_id)

                # Set conversation stickiness: for the next 2 minutes, we'll
                # respond to messages in this channel without needing pings.
                # Shorter window prevents the "answers everything" feedback loop.
                self.sticky_until[ch_id] = time.time() + 120
                logger.debug(f"Sticky convo active in #{message.channel} for 2 min")

                # Track conversation with this specific user (multi-user support)
                # This ensures the bot replies to this user's messages even after
                # the sticky conversation expires (up to 30 min)
                if ch_id not in self.conversation_tracker:
                    self.conversation_tracker[ch_id] = {}
                self.conversation_tracker[ch_id][user_id] = time.time()
                logger.debug(f"Conversation tracked with {username} in #{message.channel}")

                if ch_id not in self.reply_history:
                    self.reply_history[ch_id] = deque(maxlen=8)
                self.reply_history[ch_id].append(_pre_human)
                metrics.incr("reply.sent", persona=self.persona.id)
                if len(bursts) > 1:
                    metrics.incr("reply.burst_sent", amount=len(bursts) - 1, persona=self.persona.id)
                logger.info(f"Sent reply ({len(bursts)} burst(s)): {reply_text[:80]}")

                # Activity anchor: if they just asked "wyd"-style, remember
                # what we said we're doing so a repeat question gets the
                # same story instead of a newly invented activity.
                try:
                    if re.search(
                        r"\b(wyd|what\s+(?:are|r)\s+(?:you|u)\s+(?:doing|up\s+to)|"
                        r"whatcha\s+doing|what\s+u\s+doing|wassup|what'?s\s+up)\b",
                        trigger_text or "", re.IGNORECASE):
                        if not hasattr(self, "_wyd_answers"):
                            self._wyd_answers = {}
                        self._wyd_answers[ch_id] = (reply_text.strip()[:80], time.time())
                        if len(self._wyd_answers) > 40:
                            oldest = min(self._wyd_answers, key=lambda k: self._wyd_answers[k][1])
                            self._wyd_answers.pop(oldest, None)
                except Exception:
                    pass

                # Wind-down: we just sent the closer on a long convo — their
                # ambient lines go quiet for ~15min so we don't immediately
                # re-open the chat we just wrapped.
                if _is_wrap:
                    try:
                        self._wrap_quiet.setdefault(ch_id, {})[user_id] = \
                            time.time() + _WRAP_QUIET_S
                        # The streak resets — we've closed this conversation
                        self._convo_streak.get(ch_id, {}).pop(user_id, None)
                        # After wrapping up, sometimes stay "afk" a while —
                        # the gate ignores ambient lines but mentions still
                        # break it. A real person doesn't instantly re-open
                        # the chat they just closed.
                        if random.random() < 0.25:
                            self.afk_until[ch_id] = time.time() + random.uniform(1800, 5400)
                        logger.debug(f"[wrap] closed long convo with {username} — quiet for {_WRAP_QUIET_S}s")
                    except Exception:
                        pass

                # ── Sticker/GIF sending (low frequency, algorithmic) ────────
                # Try to send a sticker after the reply (very low chance).
                # Single-signal rule: when their message echoed our own
                # question back, the reply we just sent IS the
                # clarification — a confusion sticker on top is the
                # redundant 'huh'-then-clarify double signal from the
                # live logs. Skip it.
                _was_echo = ai_reply.is_question_echo(
                    message.content,
                    list(self.reply_history.get(ch_id, []))[:-1])
                sticker_mgr = get_sticker_manager()
                if (not _was_echo
                        and sticker_mgr.should_send_sticker(message.content, ch_id)):
                    if hasattr(message.channel, 'guild') and message.channel.guild:
                        sticker = sticker_mgr.select_sticker(
                            message.channel.guild, message.content, ch_id,
                            record=False,
                        )
                        if sticker:
                            try:
                                # Drawer-browse beat — a person scrolls the
                                # sticker panel before one lands.
                                await asyncio.sleep(
                                    human_timing.sticker_pick_delay(self.persona.id))
                                await message.channel.send(stickers=[sticker])
                                sticker_mgr.record_sticker(ch_id, sticker.id)
                                logger.info(f"Sent sticker: {sticker.name}")
                            except Exception as e:
                                logger.debug(f"Sticker send failed: {e}")

                # Try to send a GIF (low chance, or always if user requested)
                gif_mgr = get_gif_manager()
                force_gif = is_gif_request(trigger_text)
                if (force_gif or not _was_echo) and gif_mgr.should_send_gif(
                        message.content, ch_id, force=force_gif):
                    gif_query = gif_mgr.get_gif_query(message.content)
                    if not gif_query and force_gif:
                        gif_query = "cool"
                    if gif_query:
                        # A person opens the picker, searches, scrolls,
                        # sometimes re-searches for a better query. The API
                        # call is fast — the pause is the human part: the
                        # search runs now and the send lands after a
                        # realistic browse duration.
                        _browse = human_timing.gif_browse_delay(
                            self.persona.id, self.mood_engine.current_mood)
                        _browse_start = time.time()
                        gif_url = await gif_mgr.search_gif(gif_query)
                        if not gif_url:
                            # Fallback: try scraping Tenor search page
                            gif_url = await gif_mgr.search_gif_fallback(gif_query)
                        if gif_url:
                            _owed = _browse - (time.time() - _browse_start)
                            if _owed > 0:
                                logger.debug(f"GIF browse pause {_owed:.1f}s (query: {gif_query})")
                                await asyncio.sleep(_owed)
                            try:
                                await message.channel.send(gif_url)
                                gif_mgr.record_gif(ch_id)
                                logger.info(f"Sent GIF: {gif_query} -> {gif_url[:60]}")
                            except Exception as e:
                                logger.debug(f"GIF send failed: {e}")
                        elif force_gif:
                            # User requested a GIF but search failed — tell them
                            logger.warning(f"GIF search failed for query '{gif_query}'")
                        else:
                            logger.debug(f"GIF search failed for '{gif_query}'")

                # Burst reply (follow-up message) — only when the main reply
                # wasn't itself a question (double-question reads as nagging),
                # and only 40% of the time even then.
                if (burst_reply and str(burst_reply).strip() not in ("null", "None", "")
                        and "?" not in reply_text and random.random() < 0.4
                        and self.can_send(ch_id)):
                    burst_text = ai_reply.humanize(str(burst_reply).strip())[:200]
                    burst_text = server_directory.ground_channel_mentions(burst_text, message.guild) or None
                    # Don't chain bare "wbu?"-style bursts — if a generic
                    # follow-up already went out in the last few bot msgs,
                    # only a *specific* question gets through
                    if burst_text and _is_generic_followup(burst_text) and any(
                            _is_generic_followup(b)
                            for b in list(self.reply_history.get(ch_id, []))[-4:]):
                        logger.debug(f"Suppressed repeat generic burst: '{burst_text[:40]}'")
                        burst_text = None
                    if burst_text:
                        ok_burst, why_burst = output_guard.validate_outbound(
                            burst_text, persona_id=self.persona.id, surface="reply")
                        if not ok_burst:
                            metrics.incr("outbound.suppressed", surface="burst", reason=why_burst[0])
                            logger.warning(
                                f"[guard] burst suppressed ({','.join(why_burst)}): {burst_text[:80]!r}")
                            burst_text = None
                    if burst_text and ai_reply._similarity_ratio(burst_text, reply_text) < 0.5:
                        burst_delay = random.uniform(2.0, 5.0)
                        logger.debug(f"Burst in {burst_delay:.1f}s: '{burst_text[:60]}'")
                        await asyncio.sleep(burst_delay)
                        async with message.channel.typing():
                            await asyncio.sleep(random.uniform(1.5, 3.0))
                        await message.channel.send(burst_text)
                        self.record_send(ch_id)
                        self.reply_history[ch_id].append(
                            str(burst_reply).strip())
                        logger.info(f"Burst sent: {burst_text[:60]}")

                # Background web search if needed
                if search_query and str(search_query).strip() not in ("null", "None", ""):
                    query_clean = str(search_query).strip()[:120]
                    self._spawn(self._do_background_search(
                        message.channel, transcript, username, user_id, query_clean, ch_id
                    ))

                # Background memory/analysis (very low chance to save tokens)
                self._spawn(self._background_analysis(
                    transcript, username, user_id, ch_id
                ))
            else:
                logger.debug("AI decided not to reply (null reply)")

        except Exception as e:
            if "429" in str(e) or "rate_limit" in str(e).lower():
                logger.warning("Rate limit hit in reply handler")
            else:
                logger.error(f"Error processing reply: {e}")

    def _is_stale_self(self) -> bool:
        """True when this client instance is no longer the active persona —
        background work (memory writes, sends) captured at spawn time must
        not execute under a rotated-in account's namespace/session."""
        try:
            from .persona import runtime as _prt
            return _prt.active().id != self.persona.id
        except Exception:
            return False

    async def _do_background_search(self, channel, prompt: str, username: str,
                                     user_id: str, query: str, ch_id: str):
        """Run a web search in the background and send an informed follow-up."""
        try:
            await asyncio.sleep(random.uniform(3.0, 8.0))
            if self._is_stale_self():
                return
            loop = asyncio.get_running_loop()
            search_result = await loop.run_in_executor(None, web_search.search, query)
            if not search_result:
                logger.debug(f"BG search for '{query}' returned nothing")
                return

            logger.debug(f"BG search result ({len(search_result)} chars)")
            ai_data = await loop.run_in_executor(
                None, lambda: ai_reply.generate_reply_with_search(prompt, search_result)
            )
            if not ai_data:
                return

            follow_up = ai_data.get("reply")
            if follow_up and str(follow_up).strip() not in ("null", "None", ""):
                follow_up = ai_reply.humanize(str(follow_up).strip())[:300]
                ok_follow, why_follow = output_guard.validate_outbound(
                    follow_up, persona_id=self.persona.id, surface="search")
                if not ok_follow:
                    metrics.incr("outbound.suppressed", surface="search", reason=why_follow[0])
                    logger.warning(
                        f"[guard] search follow-up suppressed ({','.join(why_follow)}): {follow_up[:80]!r}")
                    return
                if self.can_send(ch_id):
                    async with channel.typing():
                        await asyncio.sleep(random.uniform(1.0, 2.5))
                    await channel.send(follow_up)
                    self.record_send(ch_id)
                    logger.info(f"BG search follow-up sent: '{follow_up[:60]}'")
        except Exception as e:
            logger.debug(f"BG search error: {e}")

    async def _background_analysis(self, transcript: str, username: str,
                                    user_id: str, ch_id: str):
        """Run memory extraction and channel analysis in background (low chance)."""
        try:
            await asyncio.sleep(random.uniform(5, 12))
            if self._is_stale_self():
                return  # rotation happened mid-sleep — writes would land
                # in the NEW persona's namespace, not the one that heard it
            loop = asyncio.get_running_loop()

            # Memory extraction (2% chance) — only for high-value messages
            if random.random() < 0.02:
                # Use user behavior classification to decide if worth extracting
                if should_store_message(transcript):
                    new_facts = await loop.run_in_executor(
                        None, lambda: ai_reply.extract_memory(transcript, username)
                    )
                    if new_facts:
                        await self._offloop(mem.update_user_memory, user_id, username, new_facts)

            # Channel topic update (0.5% chance)
            if random.random() < 0.005:
                topic = await loop.run_in_executor(
                    None, lambda: ai_reply.extract_channel_topic(transcript)
                )
                if topic:
                    await self._offloop(mem.update_channel_topic, ch_id, topic)

            # Channel style update (0.5% chance)
            if random.random() < 0.005:
                style = await loop.run_in_executor(
                    None, lambda: ai_reply.extract_channel_style(transcript)
                )
                if style:
                    await self._offloop(mem.update_channel_style, ch_id, style)

            # Self-reflection (1% chance)
            if random.random() < 0.01:
                lessons = await loop.run_in_executor(
                    None, lambda: ai_reply.self_reflect(transcript)
                )
                if lessons:
                    mem.update_channel_lessons(ch_id, lessons)

        except Exception as e:
            logger.debug(f"BG analysis error: {e}")

    async def on_raw_reaction_add(self, payload: discord.RawReactionActionEvent):
        """Notice when someone reacts to one of our messages."""
        if payload.user_id == self.user.id:
            return
        try:
            channel = self.get_channel(payload.channel_id)
            if channel is None:
                return
            # Roll BEFORE the REST call — fetch_message is one API request
            # per reaction in visible channels; on busy servers that's
            # pure rate-limit exposure for a path that exits 80% of the time.
            if random.random() > 0.20:
                return

            message = await channel.fetch_message(payload.message_id)
            if message.author != self.user:
                return

            emoji = str(payload.emoji)
            ch_id = str(channel.id)
            logger.debug(f"Someone reacted {emoji} to our message in #{channel}")

            POSITIVE_RX = {"👍", "❤️", "😂", "💀", "🔥", "😭", "💯", "W", "✅", "❤", "😍", "🤣", "😆"}
            NEGATIVE_RX = {"👎", "😒", "🙄", "💔", "❌", "🤦"}

            if not self.can_send(ch_id):
                return

            if emoji in POSITIVE_RX:
                if random.random() < 0.30:
                    counter_rx = random.choice(["😭", "💀", "🫡", "🔥"])
                    try:
                        # They notice the react next time they glance at the
                        # channel — counter-reacts never land sub-second.
                        await asyncio.sleep(
                            human_timing.counter_react_delay(self.persona.id))
                        await message.add_reaction(counter_rx)
                        logger.debug(f"Counter-reacted {counter_rx}")
                    except Exception:
                        pass
            elif emoji in NEGATIVE_RX:
                if random.random() < 0.25:
                    replies = ["lol ok", "whatever", "fair enough", "idk man", "noted"]
                    _neg = random.choice(replies)
                    await asyncio.sleep(
                        human_timing.counter_react_delay(self.persona.id) * 0.5)
                    async with channel.typing():
                        await asyncio.sleep(human_timing.typing_seconds(
                            _neg, persona_id=self.persona.id))
                    await channel.send(_neg)
                    self.record_send(ch_id)
                    logger.debug(f"Responded to negative reaction")
        except Exception as e:
            logger.debug(f"Reaction handler error: {e}")

    async def on_message_edit(self, before, after):
        """Update history cache when a message is edited."""
        ch_id = str(after.channel.id)
        if ch_id in self.history_cache:
            cache = self.history_cache[ch_id]
            for i, m in enumerate(cache):
                if m.id == after.id:
                    cache[i] = after
                    break
