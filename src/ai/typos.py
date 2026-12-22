"""Typo + self-correction simulation.

Research on human-like typing behavior (e.g. "Beyond Words", CHI '25) shows
self-editing — sending a follow-up "*word" correction — is one of the
strongest perceived-naturalness signals a chat agent can emit. The personas'
quirk lists already claimed "corrects typos with *word"; nothing implemented
it, so this module does.

Two pieces:

* ``maybe_inject(text, persona_id)`` — with a small per-persona chance,
  corrupt ONE word with a realistic typo and return
  ``(new_text, original_word)`` so the caller can fire a correction after.
  Typo types mirror real keyboard errors: adjacent-letter transposition
  (the most common), QWERTY-neighbor substitution, dropped letter,
  doubled letter.

* The caller decides whether the persona even bothers correcting — Rowan
  leaves typos standing more often than Isla does, which is itself a
  personality difference.
"""
import random
import re

# Per-persona: (chance a reply gets an injected typo, chance they correct it)
_PROFILE = {
    "eudora": (0.045, 0.70),   # notices her typos, fixes them
    "isla":   (0.055, 0.75),   # fastest, sloppiest typer — most corrections
    "rowan":  (0.030, 0.40),   # lazy — half his typos just stand there
}
_DEFAULT = (0.04, 0.60)

# QWERTY neighbor map for substitution typos
_NEIGHBORS = {}
for _row in ("qwertyuiop", "asdfghjkl", "zxcvbnm"):
    for _i, _c in enumerate(_row):
        _NEIGHBORS.setdefault(_c, []).extend(
            _row[j] for j in (_i - 1, _i + 1) if 0 <= j < len(_row))
_NEIGHBORS = {c: sorted(set(v)) for c, v in _NEIGHBORS.items()}


def _typo_variants(word: str) -> list:
    """All realistic single-error corruptions of a word."""
    out = []
    # Adjacent transposition — the classic
    for i in range(len(word) - 1):
        if word[i] != word[i + 1]:
            out.append(word[:i] + word[i + 1] + word[i] + word[i + 2:])
    # Keyboard-neighbor substitution
    for i, c in enumerate(word):
        for nb in _NEIGHBORS.get(c.lower(), []):
            out.append(word[:i] + nb + word[i + 1:])
    # Dropped letter (skip first char — a missing initial letter reads
    # as an abbreviation, not a typo)
    for i in range(1, len(word)):
        out.append(word[:i] + word[i + 1:])
    # Doubled letter
    for i, c in enumerate(word):
        out.append(word[:i] + c + c + word[i + 1:])
    # Dedup + drop non-words that equal the original
    return [v for v in dict.fromkeys(out) if v != word and v.isalpha()]


def maybe_inject(text: str, persona_id: str = "") -> tuple:
    """Possibly corrupt one word in `text`.

    Returns ``(new_text, original_word_or_None)`` — the original word lets
    the caller fire a `*word` correction message afterwards. Only fires on
    messages long enough to plausibly contain a typo, and only corrupts a
    plain alpha word ≥4 chars (never mentions, emoji, or numbers — humans
    don't "typo" those)."""
    chance, _ = _PROFILE.get(persona_id or "", _DEFAULT)
    if not text or len(text) < 35 or random.random() >= chance:
        return text, None

    words = text.split(" ")
    candidates = [
        i for i, w in enumerate(words)
        if len(w) >= 4 and w.isalpha()
    ]
    if not candidates:
        return text, None
    idx = random.choice(candidates)
    variants = _typo_variants(words[idx].lower())
    if not variants:
        return text, None

    original = words[idx]
    corrupted = random.choice(variants)
    # Preserve leading capitalization if the original had it
    if original[:1].isupper():
        corrupted = corrupted.capitalize()
    words[idx] = corrupted
    return " ".join(words), original.lower()


def corrects(persona_id: str = "") -> bool:
    """Whether this persona bothers sending the *correction this time."""
    _, corr_chance = _PROFILE.get(persona_id or "", _DEFAULT)
    return random.random() < corr_chance
