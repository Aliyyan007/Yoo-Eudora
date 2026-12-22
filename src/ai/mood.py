"""
Mood engine — simulates emotional state that drifts over time.
11 mood states that affect reply style, with content-aware nudges.
"""
import re
import time
import random
import threading
from loguru import logger


def _kw_hit(kw: str, txt: str) -> bool:
    """Substring match is wrong for word keywords — bare "w" (Discord slang
    for "win") sits inside every word containing 'w' ("what", "now",
    "weekend"), and "how" hits inside "show"/"however". Emoji and other
    non-word keywords keep plain containment since \b can't anchor them."""
    if kw[:1].isalnum() and kw[-1:].isalnum():
        return bool(re.search(rf"\b{re.escape(kw)}\b", txt))
    return kw in txt

# All possible moods
MOODS = [
    "hyped", "giddy", "happy", "playful", "proud",
    "curious", "silly",
    "bored", "tired", "flat",
    "nostalgic", "annoyed",
]

# Mood transition neighbors (prefer nearby moods over extreme jumps)
MOOD_NEIGHBORS = {
    "hyped":     ["happy", "giddy", "playful", "silly"],
    "giddy":     ["hyped", "silly", "playful", "happy"],
    "happy":     ["hyped", "playful", "curious", "bored"],
    "playful":   ["silly", "happy", "curious", "hyped"],
    "curious":   ["playful", "happy", "bored", "silly"],
    "silly":     ["playful", "giddy", "happy", "bored"],
    "proud":     ["happy", "bored", "flat"],
    "bored":     ["flat", "tired", "curious", "annoyed"],
    "tired":     ["bored", "flat"],
    "flat":      ["bored", "tired", "nostalgic", "annoyed"],
    "nostalgic": ["happy", "bored", "flat"],
    "annoyed":   ["flat", "bored", "tired"],
}

# Content keywords that nudge mood
CONTENT_NUDGES = {
    # Funny / chaotic content
    ("lmao", "lol", "died", "💀", "😭", "bro what", "npc", "blud", "nah", "skull"):
        ["silly", "playful", "hyped"],
    # Interesting / intellectual content
    ("how", "why", "explain", "wait", "actually", "what if", "interesting"):
        ["curious", "curious", "playful"],
    # Negative / conflict
    ("stop", "blocked", "hate", "worst", "ugh", "annoying", "stupid"):
        ["flat"],
    # Wholesome / warm
    ("hug", "love", "miss", "remember", "used to", "nostalgia", "good times"):
        ["happy", "nostalgic"],
    # Exciting news / wins
    ("omg", "no way", "finally", "lets go", "yooo", "w", "clutch", "gg"):
        ["hyped", "giddy", "happy"],
}


class MoodEngine:
    """Manages the bot's current mood with time-based drift and content nudges.

    Persists per-persona in shared server state — a persona returning after
    rotation resumes its last mood instead of reseeding to a random one
    (a person doesn't come back from lunch in a brand-new mood)."""

    def __init__(self, persona_id: str = ""):
        self.persona_id = persona_id
        self._last_persist = 0.0
        restored = self._restore()
        self.current_mood = restored or random.choice(MOODS)
        self.mood_set_at = time.time()
        logger.info(f"Initial mood: {self.current_mood}"
                    + (" (restored)" if restored else ""))

    def _restore(self):
        """Last persisted mood for this persona, if still a valid mood."""
        if not self.persona_id:
            return None
        try:
            from . import d1_memory as mem
            state = mem.load_server_state("persona_mood") or {}
            m = (state.get(self.persona_id) or {}).get("mood")
            return m if m in MOODS else None
        except Exception:
            return None

    def _persist(self):
        """Debounced write-behind — drift can fire per-message, so pushes
        go to a daemon thread and at most every 2 min."""
        now = time.time()
        if not self.persona_id or now - self._last_persist < 120:
            return
        self._last_persist = now
        mood, set_at = self.current_mood, self.mood_set_at

        def _w():
            try:
                from . import d1_memory as mem
                state = mem.load_server_state("persona_mood") or {}
                state[self.persona_id] = {"mood": mood, "set_at": set_at}
                mem.save_server_state("persona_mood", state)
            except Exception:
                pass
        threading.Thread(target=_w, daemon=True).start()

    def maybe_drift(self, trigger_text: str = "") -> str:
        """
        Possibly shift the mood based on:
        1. Content of the trigger message (15% chance)
        2. Time elapsed since last mood change (20-45 min drift)
        Returns the current mood after potential drift.
        """
        # ── Content-aware immediate nudges ───────────────────────────────
        if trigger_text:
            txt = trigger_text.lower()
            nudge = None
            for keywords, target_moods in CONTENT_NUDGES.items():
                if any(_kw_hit(kw, txt) for kw in keywords):
                    nudge = random.choice(target_moods)
                    break

            if nudge and nudge != self.current_mood and random.random() < 0.15:
                logger.debug(f"Mood nudge: {self.current_mood} -> {nudge} (content)")
                self.current_mood = nudge
                self.mood_set_at = time.time()
                self._persist()
                return self.current_mood

        # ── Time-based drift ─────────────────────────────────────────────
        DRIFT_MIN = 1200   # 20 min minimum
        DRIFT_MAX = 2700   # 45 min max
        elapsed = time.time() - self.mood_set_at

        if elapsed > DRIFT_MIN:
            drift_prob = min((elapsed - DRIFT_MIN) / (DRIFT_MAX - DRIFT_MIN), 1.0) * 0.3
            if random.random() < drift_prob:
                neighbors = MOOD_NEIGHBORS.get(self.current_mood, MOODS)
                new = random.choice(neighbors)
                if new != self.current_mood:
                    logger.debug(f"Mood drift: {self.current_mood} -> {new} (time-based)")
                    self.current_mood = new
                    self.mood_set_at = time.time()
                    self._persist()

        return self.current_mood

    def set_mood(self, mood: str):
        """Force-set the mood (e.g., from AI response)."""
        if mood in MOODS:
            self.current_mood = mood
            self.mood_set_at = time.time()
            self._persist()
            logger.debug(f"Mood set to: {mood}")

    def force_mood(self, mood: str):
        """Alias for set_mood — force-set the mood immediately."""
        self.set_mood(mood)
