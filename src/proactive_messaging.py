"""
Proactive messaging — aggressive dead-chat revival and random auto-chat.
Finds dead channels and revives them with natural conversation starters.
Also sends random messages to keep the bot feeling alive even when no one is talking.
"""
import asyncio
import random
import time
from typing import List, Optional, Set
from collections import deque
from loguru import logger
import discord

from .ai import reply as ai_reply
from .ai import output_guard
from .ai import d1_memory as mem  # D1-backed memory (falls back to JSON if D1 unavailable)
from .ai import engagement_topics, human_timing
from .channel_scanner import can_speak_in, is_skip_channel, find_most_active_channel
from .ai.re_engagement import get_ping_controller, get_re_engagement_tracker, select_online_user, invites_response
from .ai.engagement_log import get_engagement_log


def _persona_id(client) -> str:
    """Active persona id for pool/pace lookups ('' if unset)."""
    return getattr(getattr(client, "persona", None), "id", "") or ""


def _recent_lines(client, ch_id: str, n: int = 6):
    """Last n human message contents from the cached channel history —
    grounding context for the topic engine's channel_callback genre."""
    try:
        own = getattr(getattr(client, "user", None), "id", None)
        out = []
        for m in list(client.history_cache.get(ch_id, ())):
            if m.content and getattr(getattr(m, "author", None), "id", None) != own:
                out.append(m.content)
        return out[-n:]
    except Exception:
        return []


def _fallback_or(msg: Optional[str], persona_id: str, kind: str, ch_id: str) -> str:
    """Return the LLM message if usable, else a persona-voiced canned line
    drawn via shuffle-bag (every line used once before any repeat)."""
    if msg and len(msg) >= 3:
        ok, _why = output_guard.validate_outbound(
            msg, persona_id=persona_id, surface="proactive")
        if ok:
            return msg
    return engagement_topics.fallback_line(persona_id, kind, ch_id)


_invites_response = invites_response


class ProactiveMessenger:
    """
    Monitors channel activity and sends proactive messages to keep chat alive.
    Three modes:
    1. Dead chat revival — when a channel has been silent for X minutes
    2. Random auto-chat — periodically sends spontaneous messages to active channels
    3. Post-bump engagement — sends messages after bump batches
    """

    def __init__(
        self,
        client: discord.Client,
        channel_ids: Set[int],
        ping_role_id: Optional[int] = None,
        dead_chat_threshold_min: int = 20,  # Increased from 12 to reduce ping frequency
        check_interval_min: int = 5,
        proactive_interval_min: tuple = (30, 60),
        auto_chat_chance: float = 0.25,  # Reduced from 0.35
        revive_give_up_hours: float = 4.0,
    ):
        self.client = client
        self.channel_ids = channel_ids
        self.ping_role_id = ping_role_id
        self.dead_chat_threshold = dead_chat_threshold_min * 60
        self.check_interval = check_interval_min * 60
        # A channel silent longer than this isn't "dead", it's abandoned —
        # nobody is there to revive. Reviving (and worse, pinging) into a
        # void at 4am is the most bot-like thing the loop can do; the first
        # human message back resets the clock naturally anyway.
        self.revive_give_up_s = max(
            dead_chat_threshold_min * 60 + 1, revive_give_up_hours * 3600)
        self.proactive_interval = proactive_interval_min
        self.auto_chat_chance = auto_chat_chance
        self._running = False
        # Owner-kill-switch for pings: discord_client's stop_pinging command
        # sets this False — revives still go out, just without any
        # role/@here/user ping prefixes.
        self.pings_enabled = True
        self.last_proactive = 0
        self.last_auto_chat = time.time()
        self.last_activity: dict = {}  # channel_id -> timestamp
        # Warmup: no proactive/revive sends for a few minutes after coming
        # online — a person doesn't message the second they connect, and on
        # rotation the new account inherits genuinely-quiet channels.
        self._warmup_until = time.time() + random.uniform(360, 840)
        # Arrival beat: once per activation, the first thing after warmup —
        # a real person coming online scrolls up and joins whatever
        # conversation is still warm. Without this the post-rotation persona
        # sits silent until someone else speaks first (empty caches, dead
        # timers), which is exactly the "came online, never engaged" gap.
        # Retries for a while when the only blocker is a too-fresh lull,
        # then yields to the normal systems. The budget counts AWAKE time —
        # a persona who rotates in asleep (common: rotations don't respect
        # bedtime) and wakes hours later must still get their scroll-up
        # beat; a wall-clock deadline expires while they're unconscious,
        # which is exactly what killed it the first morning in production.
        self._arrival_done = False
        self._arrival_budget_s = 1800.0
        self._arrival_last_tick: float | None = None

    async def start_monitoring(self):
        """Start the proactive monitoring loop."""
        self._running = True
        logger.info(f"Proactive messaging started for {len(self.channel_ids)} channels")
        logger.info(f"Dead chat threshold: {self.dead_chat_threshold // 60}min | "
                    f"Check interval: {self.check_interval // 60}min | "
                    f"Auto-chat chance: {self.auto_chat_chance:.0%}")
        await self.client.wait_until_ready()

        while self._running and not self.client.is_closed():
            try:
                await self._monitor_loop()
            except Exception as e:
                logger.error(f"Proactive monitor error: {e}")
            # Jittered check interval — a metronome tick is detectable
            await asyncio.sleep(self.check_interval * random.uniform(0.7, 1.6))

    async def stop(self):
        """Stop the proactive messaging loop."""
        self._running = False

    def record_activity(self, channel_id: int):
        """Record that a message was seen in a channel."""
        self.last_activity[str(channel_id)] = time.time()
        # NOTE: called for bot msgs too — human-only interaction marking
        # happens in discord_client's `not author.bot` tracking block

    async def _send_engagement(self, channel, kind: str, message: str,
                               *, ping_kind: str = "", pinged_user=None,
                               last_human_ts: float = 0.0):
        """Shared final pipeline for every proactive engagement send.

        All proactive senders use the same ordering: sleep/daily-cap gate →
        stale-wall sweep → atomic slot reservation → settle/typing → send →
        commit → post-send bookkeeping. Ping cooldowns are deliberately
        recorded only after the Discord send lands; otherwise a rejected
        reservation or network failure burns a ping the channel never saw.
        """
        ch_id = str(channel.id)
        pid = _persona_id(self.client)
        try:
            from .ai import sleep_schedule
            if sleep_schedule.is_asleep(pid):
                logger.debug(f"[engage] #{channel.name} asleep — skipping {kind}")
                return None
        except Exception:
            pass
        try:
            if hasattr(self.client, "can_send") and not self.client.can_send(ch_id):
                logger.debug(f"[engage] #{channel.name} daily cap — skipping {kind}")
                return None
        except Exception:
            pass

        eng_log = get_engagement_log()
        history_msgs = self.client.history_cache.get(ch_id)
        await eng_log.sweep_before_send(channel, self.client.user,
                                        history_msgs=history_msgs)
        if not eng_log.can_send_engagement(
                ch_id, last_human_ts=last_human_ts,
                history_msgs=history_msgs, bot_user=self.client.user):
            logger.debug(f"[engage] #{channel.name} gated — skipping {kind}")
            return None

        reservation = await eng_log.acquire_send_slot(
            ch_id, last_human_ts=last_human_ts,
            history_msgs=history_msgs, bot_user=self.client.user)
        if reservation is None:
            logger.debug(f"[engage] #{channel.name} reservation lost — skipping {kind}")
            return None

        try:
            # If the sweep just deleted stale lines, let the channel breathe a
            # moment — old msgs vanishing the same second a new one appears is a tell
            if eng_log.seconds_since_delete(ch_id) < 45:
                await asyncio.sleep(random.uniform(8, 30))

            typing_dur = human_timing.typing_seconds(message, persona_id=pid)
            async with channel.typing():
                await asyncio.sleep(typing_dur)
            sent = await channel.send(message)
            reservation.commit(sent, kind=kind)

            try:
                if hasattr(self.client, "record_send"):
                    self.client.record_send(ch_id)
            except Exception:
                pass

            loop = asyncio.get_running_loop()
            ping_ctrl = get_ping_controller()
            try:
                if ping_kind == "role":
                    await loop.run_in_executor(None, ping_ctrl.record_role_ping, ch_id)
                elif ping_kind == "here":
                    await loop.run_in_executor(None, ping_ctrl.record_here_ping, ch_id)
                elif ping_kind == "user" and pinged_user is not None:
                    await loop.run_in_executor(
                        None, lambda: ping_ctrl.record_user_ping(
                            ch_id, user_id=pinged_user.id))
                    if hasattr(self.client, 'conversation_tracker'):
                        self.client.conversation_tracker.setdefault(ch_id, {})[
                            str(pinged_user.id)] = time.time()
            except Exception as e:
                logger.debug(f"[engage] ping bookkeeping failed after send: {e}")

            if _invites_response(message, pinged_user):
                get_re_engagement_tracker().record_bot_message(ch_id)
            logger.info(f"{kind} engagement in #{channel.name}: {message}")
            return sent
        except Exception as e:
            logger.warning(f"Failed to send {kind} engagement in #{channel.name}: {e}")
            return None
        finally:
            reservation.abort()

    async def _last_seen(self, channel_id: int) -> float:
        """Real last-activity timestamp for a channel. A fresh client has an
        empty last_activity — without this every channel reads as dead-forever
        and gets revived/pinged seconds after login (looks bot-like, and on
        rotation the new account re-pings a channel that was already pinged)."""
        ch_id = str(channel_id)
        ts = self.last_activity.get(ch_id, 0)
        if ts:
            return ts
        last = 0.0
        try:
            channel = self.client.get_channel(channel_id)
            if channel is not None:
                async for m in channel.history(limit=1):
                    last = m.created_at.timestamp()
        except Exception:
            # A failed fetch must NOT mark the channel active-now — it masks
            # real deadness for a full cycle. Leave 0 → caller treats it as
            # unknown/dead rather than freshly alive.
            return ts or 0.0
        # Channel with no history: count from now — a never-active channel
        # earns its silence like any other instead of being instantly "dead".
        ts = last or time.time()
        self.last_activity[ch_id] = ts
        return ts

    async def _monitor_loop(self):
        """
        Check all channels for:
        1. Dead chat (silent for > threshold) — revive with ping role
        2. Inactive chat (silent for > 5 min but < threshold) — random auto-chat
        """
        now = time.time()
        if now < self._warmup_until:
            return  # just came online — lurk before posting

        # Asleep — nobody revives a dead chat at 4am. Skip the whole cycle.
        from .ai import sleep_schedule
        if sleep_schedule.is_asleep(_persona_id(self.client)):
            return

        # 0. Arrival beat — the first thing a person does after connecting:
        # scroll up and join a warm conversation. Runs once per activation;
        # retried across cycles while the awake-time budget lasts because a
        # too-fresh conversation ages into eligibility within minutes. This
        # code only runs on awake cycles (the sleep gate returns above), so
        # the per-cycle drain is capped — a sleep gap must not consume the
        # window the persona never got to use.
        if not self._arrival_done:
            if self._arrival_last_tick is None:
                self._arrival_last_tick = now
            delta = now - self._arrival_last_tick
            self._arrival_last_tick = now
            self._arrival_budget_s -= min(max(delta, 0.0), 600.0)
            if self._arrival_budget_s <= 0:
                self._arrival_done = True
            else:
                try:
                    if await self._arrival_engagement():
                        self._arrival_done = True
                        self.last_proactive = now  # a send is a send — space revives after it
                        return
                except Exception as e:
                    logger.debug(f"[engage] arrival beat error: {e}")

        # 1. Dead chat revival — collect every channel silent past the
        # threshold but still inside the give-up window, then revive the
        # FRESHEST one first: the more recently humans were active, the more
        # likely someone's still around to bite. A gated channel falls
        # through to the next candidate instead of burning the cycle.
        # channel_ids is a set — iterating it picks a dead channel at
        # arbitrary, not best-first.
        if (now - self.last_proactive) > 1800:
            dead = []
            for channel_id in self.channel_ids:
                silence_duration = now - await self._last_seen(channel_id)
                if self.dead_chat_threshold < silence_duration <= self.revive_give_up_s:
                    dead.append((silence_duration, channel_id))
            for _, channel_id in sorted(dead):
                if await self._revive_dead_chat(channel_id):
                    self.last_proactive = now
                    return  # One revival per cycle

        # 2. Random auto-chat (channel has some activity but is slowing down)
        # Send a random message with auto_chat_chance probability
        # Only if: silence > 5 min, we haven't auto-chatted in 10+ min,
        # AND real humans actually spoke here in the last 30 min —
        # chatting into a bot-only/empty room is pure bot behavior.
        for channel_id in self.channel_ids:
            ch_id = str(channel_id)
            silence_duration = now - await self._last_seen(channel_id)
            if silence_duration > 300 and (now - self.last_auto_chat) > 600:
                if random.random() < self.auto_chat_chance:
                    try:
                        from .persona import runtime as _prt
                        own_ids = set(_prt.own_user_ids())
                    except Exception:
                        own_ids = set()
                    humans_30m = sum(
                        1 for m in self.client.history_cache.get(ch_id, ())
                        if not getattr(m.author, "bot", False)
                        and m.author.id not in own_ids
                        and (now - m.created_at.timestamp()) < 1800)
                    if humans_30m >= 2:
                        await self._send_random_chat(channel_id)
                        self.last_auto_chat = now
                    return  # One auto-chat per cycle

    # ── arrival beat ─────────────────────────────────────────────────────
    # A conversation whose last human line is younger than this is still
    # live — the reactive reply system owns those; barging in proactively
    # mid-burst is the interjection mistake. Older than the max age the
    # conversation is cold storage — the dead-revive path owns it instead.
    _ARRIVE_MIN_LULL_S = 240          # 4min of quiet = the lull people join in
    _ARRIVE_MAX_AGE_S = 3.5 * 3600    # beyond ~3.5h it's a revive, not a join-in

    async def _arrival_engagement(self) -> bool:
        """Once per activation: the 'just came online and scrolled up' beat.

        After rotation every proactive mechanism is blind — empty caches,
        fresh warmup, dead-chat detection armed only 20min after the last
        message, and the previous persona's own revive resetting the clock.
        Meanwhile a real person who just connected does the opposite of
        lurking for hours: they check their channels and join whatever
        conversation is still warm. This scans the configured channels'
        real history once, picks the freshest joinable conversation (human
        activity in a lull — not mid-burst, not long-dead) and contributes
        a contextually-grounded line to it. Plain text only — you don't
        ping anyone when you scroll up and join in.
        """
        now = time.time()
        try:
            from .persona import runtime as _prt
            own_ids = set(_prt.own_user_ids())
        except Exception:
            own_ids = set()
        try:
            own_ids.add(self.client.user.id)
        except Exception:
            pass

        best = None  # (last_human_ts, channel, ch_id, lines)
        candidates = list(self.channel_ids)
        random.shuffle(candidates)
        for channel_id in candidates:
            channel = self.client.get_channel(channel_id)
            if channel is None:
                continue
            if hasattr(channel, "guild") and channel.guild:
                if not can_speak_in(channel, channel.guild.me):
                    continue
            try:
                hist = [m async for m in channel.history(limit=15)]
            except Exception:
                continue
            humans = [
                m for m in hist
                if m.content
                and not getattr(m.author, "bot", False)
                and m.author.id not in own_ids
            ]
            if not humans:
                continue
            last_ts = humans[0].created_at.timestamp()  # history() is newest-first
            age = now - last_ts
            if age < self._ARRIVE_MIN_LULL_S or age > self._ARRIVE_MAX_AGE_S:
                continue
            if best is None or last_ts > best[0]:
                lines = [m.content for m in reversed(humans)][-6:]
                best = (last_ts, channel, str(channel_id), lines)

        if best is None:
            return False

        last_ts, channel, ch_id, lines = best
        loop = asyncio.get_running_loop()
        pid = _persona_id(self.client)
        topic = await loop.run_in_executor(
            None, lambda: mem.get_channel_topic_fresh(ch_id))
        message = await loop.run_in_executor(
            None, lambda: ai_reply.generate_proactive_message(
                topic, channel_id=ch_id, recent_lines=lines,
                persona_id=pid)
        )
        message = _fallback_or(message, pid, "chat", ch_id)

        sent = await self._send_engagement(
            channel, "arrival", message, last_human_ts=last_ts)
        return sent is not None

    async def _revive_dead_chat(self, channel_id: int) -> bool:
        """Send a message to revive a dead channel (with ping role).
        Uses ping controller to prevent over-pinging.
        Returns True only when a message was actually sent — the caller sets
        last_proactive on it so a gated/blocked revive doesn't burn the
        global 30-min revive window."""
        channel = self.client.get_channel(channel_id)
        if not channel:
            return False

        # Check permissions
        if hasattr(channel, 'guild') and channel.guild:
            if not can_speak_in(channel, channel.guild.me):
                return False

        ch_id = str(channel_id)
        eng_log = get_engagement_log()
        ping_ctrl = get_ping_controller()
        loop = asyncio.get_running_loop()

        # Decide the ping target FIRST — the message text is generated with
        # the pinged user's name in context so it never attributes personal
        # facts to them ("got any sketches?" to someone who never sketched).
        ping_prefix = ""
        pinged_user = None
        role = None
        if self.pings_enabled:
            if self.ping_role_id and hasattr(channel, 'guild') and channel.guild:
                role = channel.guild.get_role(self.ping_role_id)
                if role is None:
                    # ID may be stale — fall back to a name match ("chat revive",
                    # "revive", ...) so a bad/stale id never silently disables it
                    for r in channel.guild.roles:
                        if "revive" in (r.name or "").lower():
                            role = r
                            logger.info(f"[engage] revive role id stale — matched '{r.name}' by name")
                            break
                    if role is None:
                        logger.debug(f"[engage] CHAT_REVIVE_PING_ROLE {self.ping_role_id} not found in {channel.guild.name}")
            if role and ping_ctrl.can_ping_role(ch_id):
                ping_prefix = f"<@&{role.id}> "
            # @here broadcasts to everyone online — fire it at most once per
            # dead streak. If the last revive was ignored, a second broadcast
            # is just spam; later revives go user-ping or plain text.
            elif ping_ctrl.can_ping_here(ch_id) \
                    and eng_log.consecutive_fails(ch_id) == 0 \
                    and random.random() < 0.30:
                ping_prefix = "@here "
            elif ping_ctrl.can_ping_user(ch_id) and hasattr(channel, 'guild') and channel.guild:
                pinged_user = select_online_user(
                    channel.guild, exclude_ids={self.client.user.id}, channel=channel,
                    history_msgs=self.client.history_cache.get(ch_id))
                if pinged_user:
                    ping_prefix = f"<@{pinged_user.id}> "

        # Try AI-generated message first (topic-engine driven), fall back to
        # the persona-voiced shuffle-bag pool when the LLM is unavailable
        topic = await loop.run_in_executor(
            None, lambda: mem.get_channel_topic_fresh(ch_id))
        pid = _persona_id(self.client)
        message = await loop.run_in_executor(
            None, lambda: ai_reply.generate_proactive_message(
                topic, for_user=getattr(pinged_user, "display_name", None),
                channel_id=ch_id, recent_lines=_recent_lines(self.client, ch_id),
                persona_id=pid)
        )
        message = ping_prefix + _fallback_or(message, pid, "dead", ch_id)

        if role and ping_prefix.startswith("<@&"):
            ping_kind = "role"
        elif ping_prefix.startswith("@here"):
            ping_kind = "here"
        elif pinged_user:
            ping_kind = "user"
        else:
            ping_kind = ""

        sent = await self._send_engagement(
            channel, "revive", message,
            ping_kind=ping_kind, pinged_user=pinged_user,
            last_human_ts=self.last_activity.get(ch_id, 0))
        return sent is not None

    async def _send_random_chat(self, channel_id: int):
        """Send a spontaneous message to a channel (no ping role).
        LLM-first through the topic engine so the content is fresh each
        time; persona-voiced canned line only when the LLM is unavailable."""
        channel = self.client.get_channel(channel_id)
        if not channel:
            return

        # Check permissions
        if hasattr(channel, 'guild') and channel.guild:
            if not can_speak_in(channel, channel.guild.me):
                return

        ch_id = str(channel_id)
        loop = asyncio.get_running_loop()
        pid = _persona_id(self.client)
        topic = await loop.run_in_executor(
            None, lambda: mem.get_channel_topic_fresh(ch_id))
        message = await loop.run_in_executor(
            None, lambda: ai_reply.generate_proactive_message(
                topic, channel_id=ch_id,
                recent_lines=_recent_lines(self.client, ch_id),
                persona_id=pid)
        )
        message = _fallback_or(message, pid, "chat", ch_id)

        await self._send_engagement(
            channel, "auto_chat", message,
            last_human_ts=self.last_activity.get(ch_id, 0))

    async def send_post_bump_messages(self):
        """Send an engagement message after a bump batch to boost chat
        activity. ONE channel, not every channel — an account hopping rooms
        posting the same opener right after each bump is the pattern
        watchers clock. Sometimes skipped entirely — a person doesn't
        celebrate every bump."""
        # ~30% of batches get no chatter at all
        if random.random() < 0.3:
            return

        eligible = []
        for channel_id in self.channel_ids:
            channel = self.client.get_channel(channel_id)
            if not channel:
                continue
            if hasattr(channel, 'guild') and channel.guild:
                if not can_speak_in(channel, channel.guild.me):
                    continue
            ch_id = str(channel_id)
            # Skip channels with no recent human activity — posting into a
            # dead room right after bumping is the most bot-like thing there is
            if self.last_activity.get(ch_id, 0) < time.time() - 1800:
                continue
            eligible.append((channel, ch_id))
        if not eligible:
            return

        channel, ch_id = random.choice(eligible)
        logger.info(f"Sending post-bump message to #{channel.name}")

        # The "finished bumping, wandered back to chat" beat — a real pause,
        # not bump→+10s→engagement on a fixed cadence
        await asyncio.sleep(random.uniform(30, 300))

        loop = asyncio.get_running_loop()
        pid = _persona_id(self.client)
        topic = await loop.run_in_executor(
            None, lambda: mem.get_channel_topic_fresh(ch_id))
        msg = await loop.run_in_executor(
            None, lambda: ai_reply.generate_proactive_message(
                topic, channel_id=ch_id,
                recent_lines=_recent_lines(self.client, ch_id),
                persona_id=pid)
        )
        msg = _fallback_or(msg, pid, "bump", ch_id)

        await self._send_engagement(
            channel, "post_bump", msg,
            last_human_ts=self.last_activity.get(ch_id, 0))

    async def _pick_proactive_target(self):
        """Channel for the next spontaneous opener.

        Prefers the most recently active channel across all guilds — joining
        a live conversation is the most natural thing there is. When nothing
        anywhere has been active within the scan window, falls back to a
        random configured home channel: every other proactive mechanism keys
        on recent human activity (revive: silence < 4h, arrival: humans
        within 3.5h, auto-chat: within 30min), so once a server is quiet for
        a few hours the bot could never make the first move again until a
        human spoke — the exact inversion of what an engagement bot is for,
        and exactly what produced a 14-hour silent stretch in production.
        A real person doesn't go mute because the server is quiet; they
        occasionally drop a thought in their usual haunt. The shared
        engagement gate is the frequency limiter — ignored openers feed the
        backoff ladder and unanswered-wall cap, so this converges to a
        sparse drip on a dead server instead of a monologue.
        """
        best_ch = None
        best_ts = 0.0

        for guild in self.client.guilds:
            ch = await find_most_active_channel(guild, self.last_activity, max_age_hours=2)
            if ch:
                ch_id = str(ch.id)
                ts = self.last_activity.get(ch_id, 0)
                if ts > best_ts:
                    best_ts = ts
                    best_ch = ch

        if best_ch is not None:
            return best_ch

        home = []
        for channel_id in self.channel_ids:
            ch = self.client.get_channel(channel_id)
            if ch is None:
                continue
            if hasattr(ch, 'guild') and ch.guild \
                    and not can_speak_in(ch, ch.guild.me):
                continue
            home.append(ch)
        if not home:
            logger.debug("Proactive: no active channels and no home channel, skipping")
            return None
        pick = random.choice(home)
        logger.debug(f"Proactive: server quiet — spontaneous opener in #{pick.name}")
        return pick

    async def proactive_loop(self):
        """
        Background loop: occasionally send a conversation-starting message
        in the most active channel across all guilds.
        This runs separately from the dead-chat monitor and targets channels
        that ARE active (to join ongoing conversations naturally).
        """
        await self.client.wait_until_ready()

        while self._running and not self.client.is_closed():
            # Wait between proactive messages
            wait_secs = random.randint(
                self.proactive_interval[0] * 60,
                self.proactive_interval[1] * 60,
            )
            logger.debug(f"Proactive loop sleeping {wait_secs // 60}min...")
            await asyncio.sleep(wait_secs)

            if time.time() < self._warmup_until:
                continue  # still settling in — no posting right after login

            # Presence says asleep; a spontaneous conversation opener at 4am
            # contradicts it. The monitor loop already gates — this loop needs
            # the same circadian boundary before paying for scans/LLM calls.
            try:
                from .ai import sleep_schedule
                if sleep_schedule.is_asleep(_persona_id(self.client)):
                    continue
            except Exception:
                pass

            try:
                best_ch = await self._pick_proactive_target()
                if best_ch is None:
                    continue

                ch_id = str(best_ch.id)
                loop = asyncio.get_running_loop()
                pid = _persona_id(self.client)
                topic = await loop.run_in_executor(
                    None, lambda: mem.get_channel_topic_fresh(ch_id))
                msg = await loop.run_in_executor(
                    None, lambda: ai_reply.generate_proactive_message(
                        topic, channel_id=ch_id,
                        recent_lines=_recent_lines(self.client, ch_id),
                        persona_id=pid)
                )
                msg = _fallback_or(msg, pid, "chat", ch_id)

                sent = await self._send_engagement(
                    best_ch, "proactive", msg,
                    last_human_ts=self.last_activity.get(ch_id, 0))
                if sent is not None:
                    self.last_proactive = time.time()

            except Exception as e:
                logger.warning(f"Proactive loop error: {e}")
