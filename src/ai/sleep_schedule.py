"""Circadian sleep schedule — the single largest realism gap this bot had.

A real person is not equally online at 4am and 4pm. Before this module the
rotation ran personas around the clock on a metronome: equally talkative at
03:00 as at 15:00, while life_state simultaneously claimed they were "half
asleep in discord" — a self-contradiction anyone watching presence could spot.

Model (grounded in sleep-simulation bots like krxi/discord-bot and the
non-real-time chatbot literature):

* Each persona has a nightly sleep window in UK local time — a bedtime and
  a wake time that jitter per day (deterministic hash of persona+date, so
  all parts of the process agree on tonight's schedule without coordination).
* A wind-down hour before bed: replies slow down and the persona gets
  tired/quiet — the mood paces itself toward sleep.
* "asleep": ambient messages are ignored; direct pings usually wait for
  morning (the deferred-reply queue already exists for exactly this). A
  small insomnia tail keeps the schedule imperfect like a real person's —
  some nights they just can't sleep, and an occasional late ping gets a
  short drowsy reply instead of silence.
* On wake the persona is a bit groggy; pending/deferred catch-up (already
  built) delivers the "just woke up" replies naturally.

Nothing here sends messages — it only computes state. Callers:

* ``sleep_state(persona_id)`` -> "awake" | "winding_down" | "asleep"
* ``sleep_reply_chance(persona_id)`` -> probability a directed ping gets an
  immediate drowsy reply instead of a morning deferral
* ``presence_for(persona_id)`` -> discord.Status to show (idle/invisible at
  night — a person asleep doesn't show green)
* ``bump_allowed(persona_id)`` -> whether /bump should run (nobody bumps a
  server from their phone at 4am; gated by BUMP_DURING_SLEEP)

All randomness is deterministic per (persona, date) via sha256, matching
life_state's approach — restarts and persona rotations all agree on the
same schedule for a given night.
"""
import datetime as _dt
import hashlib
import random
from typing import Optional

from ..utils.delays import uk_now

# ── Per-persona sleep windows (UK local time) ────────────────────────────
# (bedtime_hour, wake_hour) as floats; jitter applied per-day.
# Students/gamers keep student/gamer hours — Rowan stays up latest.
_SCHEDULE = {
    "eudora": {"bed": 0.75, "wake": 8.75},   # ~00:45 – 08:45, art student
    "isla":   {"bed": 23.5, "wake": 8.0},    # ~23:30 – 08:00, earliest riser
    "rowan":  {"bed": 1.75, "wake": 9.5},    # ~01:45 – 09:30, gamer nights
}
_DEFAULT = {"bed": 0.5, "wake": 8.5}

# Nights with no obligations the next day shift later — Fri/Sat bedtime
# and Sat/Sun wake drift +1h (UK weekday is Mon–Fri).
_WEEKEND_NIGHT_SHIFT = 1.0

# Some nights a person just can't sleep — they stay up an extra 1-3h.
# Deliberately rare; a persona up at 4am every night is its own tell.
_INSOMNIA_CHANCE = 0.08

# While asleep, a directed ping still occasionally gets a short bleary
# reply — the phone buzzed them half-awake. Kept low: mostly they sleep.
_DROWSY_REPLY_CHANCE = 0.18

# Hour before bedtime: present but fading — slower replies, sleepier vibe.
_WIND_DOWN_HOURS = 1.0


def _hours_seed(persona_id: str, day: str, salt: str) -> float:
    """Deterministic [0,1) float for (persona, day, salt)."""
    d = hashlib.sha256(f"{persona_id}|{day}|{salt}".encode()).digest()
    return int.from_bytes(d[:4], "big") / 0xFFFFFFFF


def _today_schedule(persona_id: str, now: _dt.datetime) -> dict:
    """Tonight's bed/wake times in decimal hours, with per-day jitter."""
    pid = persona_id or "eudora"
    base = _SCHEDULE.get(pid, _DEFAULT)
    day = now.strftime("%Y-%m-%d")

    bed = base["bed"] + (_hours_seed(pid, day, "bed") - 0.5) * 0.8   # ±24min
    wake = base["wake"] + (_hours_seed(pid, day, "wake") - 0.5) * 0.8

    # Weekend drift: Fri/Sat nights (bed) and Sat/Sun mornings (wake) later
    wd = now.weekday()  # Mon=0 … Sun=6
    if wd in (4, 5):                       # Fri/Sat night
        bed += _WEEKEND_NIGHT_SHIFT
    if wd in (5, 6):                       # Sat/Sun morning
        wake += _WEEKEND_NIGHT_SHIFT

    # Insomnia — a few nights they just don't sleep at the normal time
    insomnia = _hours_seed(pid, day, "insomnia") < _INSOMNIA_CHANCE
    if insomnia:
        bed += 1.0 + _hours_seed(pid, day, "insomnia_len") * 2.0

    bed %= 24.0
    wake %= 24.0
    return {"bed": bed, "wake": wake, "insomnia": insomnia}


def _hour_of_day(now: _dt.datetime) -> float:
    return now.hour + now.minute / 60.0 + now.second / 3600.0


def sleep_state(persona_id: str, now: Optional[_dt.datetime] = None) -> str:
    """"awake" | "winding_down" | "asleep" for the persona right now."""
    now = now or uk_now()
    sched = _today_schedule(persona_id, now)
    h = _hour_of_day(now)
    bed, wake = sched["bed"], sched["wake"]

    if bed <= wake:     # e.g. bed 0.75, wake 8.75 → asleep h in [bed, wake)
        asleep = bed <= h < wake
    else:               # bed before midnight (23.5) → asleep wraps midnight
        asleep = h >= bed or h < wake
    if asleep:
        return "asleep"

    # Wind-down: the last stretch before bed — within _WIND_DOWN_HOURS of bed
    dist_to_bed = (bed - h) % 24.0
    if dist_to_bed <= _WIND_DOWN_HOURS:
        return "winding_down"
    return "awake"


def is_asleep(persona_id: str, now: Optional[_dt.datetime] = None) -> bool:
    return sleep_state(persona_id, now) == "asleep"


def reply_pace_multiplier(persona_id: str, now: Optional[_dt.datetime] = None) -> float:
    """Latency multiplier for the current state — wind-down slows the
    persona the way a fading person does; asleep replies are drowsy."""
    state = sleep_state(persona_id, now)
    if state == "asleep":
        return 1.5
    if state == "winding_down":
        return 1.25
    return 1.0


def sleep_reply_chance(persona_id: str, now: Optional[_dt.datetime] = None) -> float:
    """Chance a DIRECTED message (mention/reply-to-us) gets answered while
    asleep vs deferred to the morning. 0 while awake."""
    if sleep_state(persona_id, now) != "asleep":
        return 1.0
    return _DROWSY_REPLY_CHANCE


def presence_for(persona_id: str, now: Optional[_dt.datetime] = None):
    """Discord presence to show for the current sleep state, or None to
    leave presence management to mood mapping.

    A sleeping person doesn't show green — late-night online presence while
    also never answering is a readable tell. Deep sleep goes invisible a
    third of nights (phone face-down); otherwise idle."""
    state = sleep_state(persona_id, now)
    if state == "asleep":
        import discord
        now = now or uk_now()
        day = now.strftime("%Y-%m-%d")
        if _hours_seed(persona_id or "eudora", day, "invisible") < 0.35:
            return discord.Status.invisible
        return discord.Status.idle
    if state == "winding_down":
        import discord
        return discord.Status.idle
    return None


def prompt_context(persona_id: str, now: Optional[_dt.datetime] = None) -> str:
    """Extra system-prompt line describing the persona's physical state —
    keeps a 3am reply actually *written* like a 3am reply."""
    state = sleep_state(persona_id, now)
    if state == "asleep":
        return ("[physical state: you were ASLEEP and their ping half-woke "
                "you — reply like someone checking their phone at 3am: very "
                "short, lowercase, drowsy, maybe grumpy or confused. no "
                "questions back, no energy.]\n")
    if state == "winding_down":
        return ("[physical state: late evening, you're tired and heading to "
                "bed soon — keep it short and low-energy.]\n")
    return ""


def bump_allowed(persona_id: str, now: Optional[_dt.datetime] = None) -> bool:
    """Whether the bump scheduler should fire right now.

    A user account firing /bump every 2-4h through the night is one of the
    loudest bot tells there is — real server members who bump do it during
    waking hours. BUMP_DURING_SLEEP=1 restores the old 24/7 behaviour for
    operators who'd rather keep the cadence."""
    import os
    if (os.getenv("BUMP_DURING_SLEEP") or "").strip() == "1":
        return True
    return not is_asleep(persona_id, now)


def schedule_info(persona_id: str, now: Optional[_dt.datetime] = None) -> dict:
    """Debug snapshot of tonight's schedule."""
    now = now or uk_now()
    sched = _today_schedule(persona_id, now)
    return {
        "state": sleep_state(persona_id, now),
        "bed_hour": round(sched["bed"], 2),
        "wake_hour": round(sched["wake"], 2),
        "insomnia": sched["insomnia"],
        "uk_time": now.strftime("%H:%M"),
    }
