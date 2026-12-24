"""Unit tests for the structural addressee tracker.

These pin the resolution logic itself: pair-completion, vocative-binding,
dyad-alternation, and every escape hatch. End-to-end funnel behavior lives
in test_foreign_thread_sim.py.
"""
import time

from src.ai.addressee import (
    AddresseeTracker, is_broadcast_text, has_counter_question,
    is_question_text,
)

BOT = 1
ALI = 100
SHERRY = 200
BOB = 300


def tracker():
    return AddresseeTracker()


def resolve(tr, ch, sender, content, now, **kw):
    kw.setdefault("bot_ids", {BOT})
    return tr.resolve(ch, sender, content, now, **kw)


# ── content helpers ──────────────────────────────────────────────────

def test_broadcast_markers():
    assert is_broadcast_text("hey guys whats up")
    assert is_broadcast_text("anyone awake?")
    assert is_broadcast_text("you all need to see this")
    assert not is_broadcast_text("i'm 22 years old and you")
    assert not is_broadcast_text("how are you?")


def test_counter_questions():
    assert has_counter_question("i'm 22 and you")
    assert has_counter_question("wby")
    assert has_counter_question("good, u?")
    assert has_counter_question("nice, what about you?")
    assert not has_counter_question("how are you?")
    assert not has_counter_question("you look nice today")


def test_question_detection():
    assert is_question_text("how are you?")
    assert is_question_text("you single?")
    assert is_question_text("is anyone here")
    assert not is_question_text("you single")   # bare elliptical — no mark
    assert not is_question_text("i'm fine")
    assert not is_question_text("")


# ── pair-completion ──────────────────────────────────────────────────

def test_pair_completion_basic():
    """Ali asks sherry something explicitly (reply/mention). Her next open
    message completes the pair — it is NOT an open question to the room,
    even when it contains a counter-question."""
    tr = tracker()
    now = time.time()
    tr.observe("c", ALI, now - 30, directed_at={SHERRY},
               content="how old are you?", message_id=1)
    v = resolve(tr, "c", SHERRY, "i'm 22 years old and you", now)
    assert v.tier == "high"
    assert v.signal == "pair-completion"
    assert v.partner_id == ALI


def test_pair_completion_expires():
    tr = tracker()
    now = time.time()
    tr.observe("c", ALI, now - 130, directed_at={SHERRY},
               content="how old are you?", message_id=1)
    v = resolve(tr, "c", SHERRY, "i'm 22 and you", now)
    assert v.tier == "open", v.signal


def test_pair_closed_once_sender_speaks():
    """Once sherry answered AND the exchange went quiet past the burst
    gap, the pair is closed — her later lines are fresh floor openings."""
    tr = tracker()
    now = time.time()
    tr.observe("c", ALI, now - 60, directed_at={SHERRY},
               content="how old are you?", message_id=1)
    tr.observe("c", SHERRY, now - 50, content="i'm 22 and you", message_id=2)
    v = resolve(tr, "c", SHERRY, "anyway whats for lunch", now)
    # 50s of silence since her answer — exchange lapsed
    assert v.tier == "open", v.signal


def test_pair_survives_split_message_burst():
    """People split constantly: 'i'm 22' then 'and you?' as two messages.
    The counter-question must still bind to the pair — the burst is one
    continuous exchange."""
    tr = tracker()
    now = time.time()
    tr.observe("c", ALI, now - 30, directed_at={SHERRY},
               content="how old are you?", message_id=1)
    tr.observe("c", SHERRY, now - 10, content="i'm 22", message_id=2)
    v = resolve(tr, "c", SHERRY, "and you?", now)
    assert v.tier == "high", v.signal
    assert v.signal == "pair-completion"


def test_pair_survives_longer_exchange():
    """A rolling exchange stays bound through several alternating turns."""
    tr = tracker()
    now = time.time()
    tr.observe("c", ALI, now - 100, directed_at={SHERRY},
               content="how old are you?", message_id=1)
    tr.observe("c", SHERRY, now - 90, content="22, you?", message_id=2)
    tr.observe("c", ALI, now - 80, content="25", message_id=3)
    tr.observe("c", SHERRY, now - 70, content="nice lol", message_id=4)
    v = resolve(tr, "c", SHERRY, "where you from btw?", now - 60)
    assert v.tier == "high", v.signal


def test_bot_question_creates_no_foreign_pair():
    """When the BOT asked the question, the answer is plausibly for us —
    never foreign."""
    tr = tracker()
    now = time.time()
    tr.observe("c", BOT, now - 30, directed_at={SHERRY},
               content="how old are you?", is_bot_side=True, message_id=1)
    v = resolve(tr, "c", SHERRY, "i'm 22 and you", now)
    assert v.tier == "open", v.signal


def test_current_message_excluded():
    """The message being resolved is already in the log when the funnel
    runs — it must not count as its own context (or every pair would look
    closed)."""
    tr = tracker()
    now = time.time()
    tr.observe("c", ALI, now - 30, directed_at={SHERRY},
               content="how old are you?", message_id=1)
    tr.observe("c", SHERRY, now, content="i'm 22 and you", message_id=2)
    # without exclusion the sender's own turn closes the pair instantly
    v = resolve(tr, "c", SHERRY, "i'm 22 and you", now, exclude_mid=2)
    assert v.tier == "high", v.signal


# ── vocative-binding ─────────────────────────────────────────────────

def test_vocative_binding_followups_inherit():
    """'hey! mr. alien' followed by 'how are you?' — the follow-up inherits
    the addressee of the greeting."""
    tr = tracker()
    now = time.time()
    tr.observe("c", ALI, now - 8, directed_at={BOB},
               content="hey! mr alien", message_id=1)
    v = resolve(tr, "c", ALI, "how are you?", now)
    assert v.tier == "high"
    assert v.signal == "vocative-binding"
    assert v.partner_id == BOB


def test_vocative_binding_expires():
    tr = tracker()
    now = time.time()
    tr.observe("c", ALI, now - 90, directed_at={BOB},
               content="hey bob", message_id=1)
    v = resolve(tr, "c", ALI, "how is everyone doing today?", now)
    assert v.tier == "open", v.signal


def test_vocative_binding_bot_target_not_foreign():
    """'hey isla' then 'how are you?' — addressed to the BOT, must stay
    answerable."""
    tr = tracker()
    now = time.time()
    tr.observe("c", ALI, now - 8, directed_at={BOT},
               content="hey isla", message_id=1)
    v = resolve(tr, "c", ALI, "how are you?", now)
    assert v.tier == "open", v.signal


def test_im_talking_to_you_case():
    """Screenshot case: ali replied to sherry ('you single'), then the
    open follow-up 'im talking to you' inherits sherry as addressee."""
    tr = tracker()
    now = time.time()
    tr.observe("c", ALI, now - 10, directed_at={SHERRY},
               content="are you single or mingle?", message_id=1)
    v = resolve(tr, "c", ALI, "im talking to you", now)
    assert v.tier == "high", v.signal
    assert v.partner_id == SHERRY


# ── dyad-alternation ─────────────────────────────────────────────────

def test_strict_dyad_question_is_high():
    tr = tracker()
    now = time.time()
    tr.observe("c", ALI, now - 50, content="yo", message_id=1)
    tr.observe("c", SHERRY, now - 40, content="heyy", message_id=2)
    tr.observe("c", ALI, now - 30, content="how was work", message_id=3)
    tr.observe("c", SHERRY, now - 20, content="long lol", message_id=4)
    v = resolve(tr, "c", ALI, "you doing anything after?", now)
    assert v.tier == "high"
    assert v.signal == "dyad-alternation"


def test_dyad_non_question_is_medium():
    tr = tracker()
    now = time.time()
    tr.observe("c", ALI, now - 50, content="yo", message_id=1)
    tr.observe("c", SHERRY, now - 40, content="heyy", message_id=2)
    tr.observe("c", ALI, now - 30, content="how was work", message_id=3)
    tr.observe("c", SHERRY, now - 20, content="long lol", message_id=4)
    v = resolve(tr, "c", ALI, "nice nice", now)
    assert v.tier == "medium"


def test_bot_interjection_does_not_break_dyad():
    """The bot butting in must not dissolve the dyad and license further
    interjections — the self-reinforcing loop. Bot turns are excluded."""
    tr = tracker()
    now = time.time()
    tr.observe("c", ALI, now - 60, content="yo", message_id=1)
    tr.observe("c", SHERRY, now - 50, content="heyy", message_id=2)
    tr.observe("c", BOT, now - 45, content="hey everyone!",
               is_bot_side=True, message_id=9)   # bot butts in, ignored
    tr.observe("c", ALI, now - 30, content="how was work", message_id=3)
    tr.observe("c", SHERRY, now - 20, content="long lol", message_id=4)
    v = resolve(tr, "c", ALI, "you doing anything after?", now)
    assert v.tier == "high", v.signal


def test_third_party_not_in_dyad_stays_open():
    """Bob is not part of the ali-sherry exchange — his open question to
    the room is genuinely open."""
    tr = tracker()
    now = time.time()
    tr.observe("c", ALI, now - 50, content="yo", message_id=1)
    tr.observe("c", SHERRY, now - 40, content="heyy", message_id=2)
    tr.observe("c", ALI, now - 30, content="how was work", message_id=3)
    tr.observe("c", SHERRY, now - 20, content="long lol", message_id=4)
    v = resolve(tr, "c", BOB, "anyone up for valorant?", now)
    assert v.tier == "open", v.signal


def test_slow_gaps_dissolve_dyad():
    tr = tracker()
    now = time.time()
    tr.observe("c", ALI, now - 240, content="yo", message_id=1)
    tr.observe("c", SHERRY, now - 140, content="heyy", message_id=2)
    tr.observe("c", ALI, now - 130, content="how was work", message_id=3)
    tr.observe("c", SHERRY, now - 120, content="long lol", message_id=4)
    v = resolve(tr, "c", ALI, "you busy later?", now)
    # turn window is 150s — the first turn expired, not enough for a dyad
    assert v.tier == "open", v.signal


# ── escape hatches ───────────────────────────────────────────────────

def test_invocation_escapes_binding():
    tr = tracker()
    now = time.time()
    tr.observe("c", ALI, now - 8, directed_at={SHERRY},
               content="hey sherry", message_id=1)
    v = resolve(tr, "c", ALI, "isla what do you think?", now,
                invokes_bot=True)
    assert v.tier == "open"


def test_broadcast_escapes_binding():
    tr = tracker()
    now = time.time()
    tr.observe("c", ALI, now - 8, directed_at={SHERRY},
               content="hey sherry", message_id=1)
    v = resolve(tr, "c", ALI, "guys look at this lol", now)
    assert v.tier == "open"
    assert v.signal == "broadcast-frame"


def test_single_user_open_floor():
    """One user alone in a quiet channel — classic ambient. Nothing foreign."""
    tr = tracker()
    now = time.time()
    tr.observe("c", ALI, now - 30, content="bored af", message_id=1)
    v = resolve(tr, "c", ALI, "anyone wanna chat?", now)
    assert v.tier == "open"


def test_dedupe_removes_redelivery():
    tr = tracker()
    now = time.time()
    tr.observe("c", ALI, now, content="hi", message_id=7)
    tr.observe("c", ALI, now, content="hi", message_id=7)
    assert len(tr._turns["c"]) == 1
