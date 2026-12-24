"""End-to-end foreign-thread suppression — the screenshot bug.

Reproduces the exact production failure: the bot answered open messages
that were structurally part of an exchange between two other users
("i'm 22 years old and you" — a counter-question meant for the person who
asked; "how are you?" following "hey! mr. alien"; "im talking to you"
after a reply-button chain). Equally pinned: the escape hatches — the bot
must still answer when it's genuinely part of the conversation, when
explicitly invoked mid-dyad, and when a third party opens to the room.

Suppression paths are deterministic (they return before any random roll).
Positive controls pin determinism through the mention/sticky paths.
"""
import random

import pytest


# ── the screenshot scenarios ─────────────────────────────────────────

async def test_counter_question_inside_pair_not_answered(world):
    """THE bug: ali reply-asks sherry 'how old are you?', sherry's open
    'i'm 22 years old and you' completes their pair — the bot must NOT
    jump in with its own age."""
    sherry = world.person("sherry23")
    ali = world.person("aliyyan")
    m0 = await world.say(sherry, "any other questions", advance=20)
    await world.say(ali, "how old are you?", reply_to=m0, advance=20)

    sent_before = len(world.sent())
    await world.say(sherry, "i'm 22 years old and you", advance=40)

    assert len(world.sent()) == sent_before, \
        f"bot answered a counter-question inside someone else's pair: {world.sent()[-1:]}"


async def test_vocative_followup_question_not_answered(world):
    """'hey! mr. alien' then 'how are you?' — the question inherits the
    vocative addressee. The bot must not answer as if asked."""
    alien = world.person("mr. alien")
    ali = world.person("aliyyan")
    await world.say(alien, "yoo chat", advance=20)
    await world.say(ali, "hey! mr. alien", advance=15)

    sent_before = len(world.sent())
    await world.say(ali, "how are you?", advance=40)

    assert len(world.sent()) == sent_before, \
        f"bot grabbed a question addressed to mr. alien: {world.sent()[-1:]}"


async def test_im_talking_to_you_not_about_bot(world):
    """Reply-chain 'are you single or mingle?' then open 'im talking to
    you' — 'you' is sherry, not the bot."""
    sherry = world.person("sherry23")
    ali = world.person("aliyyan")
    m0 = await world.say(sherry, "i will be back soon me", advance=20)
    await world.say(ali, "are you single or mingle?", reply_to=m0, advance=15)

    sent_before = len(world.sent())
    await world.say(ali, "im talking to you", advance=40)

    assert len(world.sent()) == sent_before, \
        f"bot interjected into a reply-chain continuation: {world.sent()[-1:]}"


async def test_split_message_counter_question_not_answered(world):
    """People split messages constantly: 'i'm 22' then 'and you?' as two
    separate sends. The second one must STILL bind to the pair — the burst
    is one continuous exchange, not two independent messages."""
    sherry = world.person("sherry23")
    ali = world.person("aliyyan")
    m0 = await world.say(sherry, "any other questions", advance=15)
    await world.say(ali, "how old are you?", reply_to=m0, advance=15)
    await world.say(sherry, "i'm 22", advance=8)

    sent_before = len(world.sent())
    await world.say(sherry, "and you?", advance=40)

    assert len(world.sent()) == sent_before, \
        f"bot answered a split-burst counter-question: {world.sent()[-1:]}"


async def test_rapid_dyad_open_question_not_grabbed(world):
    """Two users rapid-firing — their open questions inside the exchange
    are for each other even without explicit vocatives."""
    sherry = world.person("sherry23")
    ali = world.person("aliyyan")
    await world.say(ali, "yo sherry", advance=12)
    await world.say(sherry, "heyy", advance=12)
    await world.say(ali, "how was work", advance=12)
    await world.say(sherry, "long lol", advance=12)

    sent_before = len(world.sent())
    await world.say(ali, "you doing anything after?", advance=40)

    assert len(world.sent()) == sent_before, \
        f"bot grabbed a dyad-internal question: {world.sent()[-1:]}"


# ── escape hatches — the vibe must survive ───────────────────────────

async def test_own_conversation_unaffected(world):
    """The critical non-regression: a normal bot↔user conversation must
    keep flowing. Alice mentions the bot, bot replies, her open follow-up
    still gets answered — no foreign structure exists."""
    alice = world.alice
    await world.say(alice, f"<@{world.bot_user.id}> hey how are you")
    assert world.bot_said_something(), "mention went unanswered"

    sent_before = len(world.sent())
    await world.say(alice, "what are you up to today?", advance=40)
    assert len(world.sent()) > sent_before, \
        "bot went silent in its own conversation — the gate is over-firing"


async def test_invocation_breaks_out_of_dyad(world):
    """Mid-dyad, ali explicitly calls the bot by name — the invocation
    escapes thread binding and must be answered."""
    sherry = world.person("sherry23")
    ali = world.person("aliyyan")
    m0 = await world.say(sherry, "brb in a bit", advance=15)
    await world.say(ali, "are you coming later?", reply_to=m0, advance=15)

    persona_name = world.client.persona.name
    # pin the occasional-silence roll OFF — invocation paths are otherwise
    # deterministic; this test asserts they fire, not that they sometimes do
    orig = random.random
    random.random = lambda: 0.99
    try:
        sent_before = len(world.sent())
        await world.say(ali, f"hey {persona_name} what do you think?", advance=60)
    finally:
        random.random = orig
    assert len(world.sent()) > sent_before, \
        "explicit mid-dyad invocation went unanswered"


async def test_broadcast_frame_is_open_floor(world):
    """'guys' reframes the message to the room even inside a vocative
    binding — the bot may engage (deterministic path: random pinned to
    always-reply)."""
    sherry = world.person("sherry23")
    ali = world.person("aliyyan")
    await world.say(ali, "hey sherry23", advance=15)

    orig = random.random
    random.random = lambda: 0.0
    try:
        sent_before = len(world.sent())
        await world.say(ali, "guys did you see the news today?", advance=60)
    finally:
        random.random = orig
    assert len(world.sent()) > sent_before, \
        "broadcast frame inside a binding should still be answerable"


async def test_third_party_open_question_answerable(world):
    """Bob is not in the ali↔sherry dyad — his open question is genuinely
    open floor."""
    sherry = world.person("sherry23")
    ali = world.person("aliyyan")
    bob = world.bob
    await world.say(ali, "yo sherry", advance=12)
    await world.say(sherry, "heyy", advance=12)
    await world.say(ali, "how was work", advance=12)
    await world.say(sherry, "long lol", advance=12)

    orig = random.random
    random.random = lambda: 0.0
    try:
        sent_before = len(world.sent())
        await world.say(bob, "does anyone want to play some games later?", advance=60)
    finally:
        random.random = orig
    assert len(world.sent()) > sent_before, \
        "a third party's open floor question should stay answerable"


async def test_dyad_expiry_returns_open_floor(world):
    """After the exchange dies down, the floor opens again — suppression
    must not leak into the future."""
    sherry = world.person("sherry23")
    ali = world.person("aliyyan")
    m0 = await world.say(sherry, "talk later?", advance=15)
    await world.say(ali, "sure, when?", reply_to=m0, advance=15)

    await world.quiet(400)   # exchange dies — well past all windows

    orig = random.random
    random.random = lambda: 0.0
    try:
        sent_before = len(world.sent())
        # deliberately NO broadcast marker here — this must pass because
        # the binding expired, not because the message escapes framing
        await world.say(ali, "what are you up to this weekend?", advance=60)
    finally:
        random.random = orig
    assert len(world.sent()) > sent_before, \
        "expired dyad should not suppress later open-floor chat"


# ── funnel-level pinning (deterministic, randomness-free) ────────────

async def test_funnel_reason_names_the_signal(world):
    """The decision log must say WHY — operators debugging silence should
    see the structural reason, not a bare skip."""
    sherry = world.person("sherry23")
    ali = world.person("aliyyan")
    m0 = await world.say(sherry, "any other questions", advance=15)
    await world.say(ali, "how old are you?", reply_to=m0, advance=15)

    # world.say pumps the virtual clock — a direct on_message await would
    # hang on typing delays if suppression ever regressed
    m = await world.say(sherry, "i'm 22 and you", advance=40)
    should, reason = world.client._should_respond(m)
    assert not should
    assert "foreign-thread" in reason, reason
    assert "pair-completion" in reason, reason
