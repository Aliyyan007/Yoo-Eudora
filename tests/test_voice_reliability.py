"""Regression tests for voice output reliability and VC nudge targeting."""
from __future__ import annotations

import time
from types import SimpleNamespace

import asyncio
import msgpack
import pytest

from src.voice.tts import FishAudioTTS, TTSConfig, supports_custom_prosody
from src.voice.manager import VoiceManager
import src.ai.channel_nature as channel_nature


class _FakeWS:
    def __init__(self, messages=None):
        self.sent = []
        self.messages = list(messages or [])
        self.state = SimpleNamespace(name="OPEN")
        self.closed = False

    async def send(self, data):
        self.sent.append(data)

    async def close(self):
        self.closed = True
        self.state = SimpleNamespace(name="CLOSED")

    def __aiter__(self):
        return self

    async def __anext__(self):
        if not self.messages:
            raise StopAsyncIteration
        return self.messages.pop(0)


@pytest.mark.asyncio
async def test_free_fish_model_omits_custom_prosody(monkeypatch):
    fake_ws = _FakeWS()
    connect_calls = []

    async def fake_connect(url, **kwargs):
        connect_calls.append((url, kwargs))
        return fake_ws

    monkeypatch.setattr("src.voice.tts.websockets.connect", fake_connect)
    tts = FishAudioTTS(TTSConfig(
        api_key="key", voice_id="voice", model="s3-pro-free",
        speed=1.03, volume_db=-2.0,
    ))

    await tts.open()
    payload = msgpack.unpackb(fake_ws.sent[0], raw=False)
    request = payload["request"]

    assert "prosody" not in request
    assert connect_calls[0][1]["additional_headers"]["model"] == "s3-pro-free"
    await tts.close()


@pytest.mark.asyncio
async def test_paid_fish_model_keeps_custom_prosody(monkeypatch):
    fake_ws = _FakeWS()

    async def fake_connect(url, **kwargs):
        return fake_ws

    monkeypatch.setattr("src.voice.tts.websockets.connect", fake_connect)
    tts = FishAudioTTS(TTSConfig(
        api_key="key", voice_id="voice", model="s3-pro",
        speed=1.08, volume_db=1.5,
    ))

    await tts.open()
    payload = msgpack.unpackb(fake_ws.sent[0], raw=False)

    assert payload["request"]["prosody"] == {"speed": 1.08, "volume": 1.5}
    assert supports_custom_prosody("s3-pro")
    await tts.close()


@pytest.mark.asyncio
async def test_fish_error_event_is_recorded():
    error = msgpack.packb({"event": "error", "error": "unsupported_parameter"}, use_bin_type=True)
    tts = FishAudioTTS(TTSConfig(api_key="key", voice_id="voice"))
    tts._ws = _FakeWS([error])

    await tts._read_loop()

    assert "unsupported_parameter" in (tts.last_error or "")


@pytest.mark.asyncio
async def test_cancelled_voice_stream_records_partial_reply(monkeypatch):
    from src.discord_client import AIPersonaClient
    from src.ai import llm

    client = AIPersonaClient.__new__(AIPersonaClient)
    client.persona = SimpleNamespace(name="isla")
    history = []

    async def build_prompt(_user_id, _transcript, _hints=None):
        return "Ali", history, "system", "user"

    client._build_voice_prompt = build_prompt

    def stalled_sync_stream():
        yield "First sentence."
        time.sleep(0.35)

    monkeypatch.setattr(llm, "call_voice_stream", lambda *args, **kwargs: stalled_sync_stream())

    stream = client._stream_voice_transcript(123, "hello")
    assert await stream.__anext__() == "First sentence."

    with pytest.raises(asyncio.TimeoutError):
        await asyncio.wait_for(stream.__anext__(), timeout=0.05)

    assert history == [("Isla", "First sentence.")]
    await asyncio.sleep(0.4)


def test_pipeline_never_randomizes_prosody_on_free_fish_models(monkeypatch):
    import src.voice.pipeline as pipeline_mod

    monkeypatch.setattr(pipeline_mod, "_HAS_GROQ_WHISPER", False)
    monkeypatch.setattr(pipeline_mod, "_HAS_WHISPER", False)
    pipeline = pipeline_mod.VoicePipeline(
        TTSConfig(api_key="key", voice_id="voice", model="s2.1-pro-free"),
        lambda *_: None,
        bot_id=999,
    )

    cfg = pipeline._random_tts_cfg({"vol_db": 8.0, "speed_mult": 1.5})

    assert cfg.speed == 1.0
    assert cfg.volume_db == 0.0


@pytest.mark.asyncio
async def test_zero_audio_full_reply_retries_on_fresh_tts_stream(monkeypatch):
    import src.voice.pipeline as pipeline_mod

    monkeypatch.setattr(pipeline_mod, "_HAS_GROQ_WHISPER", False)
    monkeypatch.setattr(pipeline_mod, "_HAS_WHISPER", False)
    instances = []

    class FakeTTS:
        def __init__(self, cfg):
            self.cfg = cfg
            self.index = len(instances)
            self.last_error = None
            instances.append(self)

        async def open(self):
            if self.index == 0:
                self.last_error = "websocket closed 1008: unsupported_parameter"

        async def push_text(self, _text):
            pass

        async def flush(self):
            pass

        async def end_turn(self):
            pass

        async def packets(self):
            if self.index == 1:
                yield b"ogg-chunk"

        async def close(self):
            pass

    class FakeDemux:
        def __init__(self):
            self._pending = []

        def feed(self, _chunk):
            self._pending.append(b"opus-frame")

        def packets(self):
            out, self._pending = self._pending, []
            return out

        def flush(self):
            return []

    class FakeVoiceClient:
        def __init__(self):
            self.playing = False

        def is_connected(self):
            return True

        def is_playing(self):
            return self.playing

        def stop(self):
            self.playing = False

        def play(self, _source, after=None):
            self.playing = False
            if after:
                after(None)

    monkeypatch.setattr(pipeline_mod, "FishAudioTTS", FakeTTS)
    monkeypatch.setattr(pipeline_mod, "OggDemuxer", FakeDemux)
    pipeline = pipeline_mod.VoicePipeline(
        TTSConfig(api_key="key", voice_id="voice", model="s3-pro"),
        lambda *_: None,
        bot_id=999,
    )
    pipeline._voice_client = FakeVoiceClient()
    pipeline._loop = asyncio.get_running_loop()
    monkeypatch.setattr(pipeline, "start_comfort_noise", lambda: None)

    await pipeline._speak(
        "hello there",
        tts_cfg=TTSConfig(api_key="key", voice_id="voice", model="s3-pro", speed=1.08, volume_db=1.5),
    )

    assert len(instances) == 2
    assert instances[1].cfg.speed == 1.0
    assert instances[1].cfg.volume_db == 0.0


@pytest.mark.asyncio
async def test_stream_tts_failure_preserves_generated_reply_for_fallback(monkeypatch):
    import src.voice.pipeline as pipeline_mod

    monkeypatch.setattr(pipeline_mod, "_HAS_GROQ_WHISPER", False)
    monkeypatch.setattr(pipeline_mod, "_HAS_WHISPER", False)

    class SilentTTS:
        last_error = "stream ended without audio"

        async def open(self):
            pass

        async def push_text(self, _text):
            pass

        async def flush(self):
            pass

        async def end_turn(self):
            pass

        async def packets(self):
            if False:
                yield b"unreachable"

        async def close(self):
            pass

    class FakeVoiceClient:
        def is_connected(self):
            return True

        def is_playing(self):
            return False

        def stop(self):
            pass

        def play(self, _source, after=None):
            if after:
                after(None)

    async def reply_stream():
        yield "Hello there. "

    pipeline = pipeline_mod.VoicePipeline(
        TTSConfig(api_key="key", voice_id="voice"),
        lambda *_: None,
        bot_id=999,
    )
    pipeline._voice_client = FakeVoiceClient()
    pipeline._loop = asyncio.get_running_loop()
    monkeypatch.setattr(pipeline, "start_comfort_noise", lambda: None)
    tts = SilentTTS()

    spoken, reply_text = await pipeline._speak_stream(reply_stream(), tts, tts.open())

    assert spoken is False
    assert "Hello there" in reply_text


@pytest.mark.asyncio
async def test_stream_partial_tts_failure_recovers_only_unheard_tail(monkeypatch):
    import src.voice.pipeline as pipeline_mod

    monkeypatch.setattr(pipeline_mod, "_HAS_GROQ_WHISPER", False)
    monkeypatch.setattr(pipeline_mod, "_HAS_WHISPER", False)

    class PartiallyFailingTTS:
        def __init__(self):
            self.last_error = None
            self.pushes = 0

        async def open(self):
            pass

        async def push_text(self, _text):
            self.pushes += 1
            if self.pushes == 2:
                raise RuntimeError("websocket closed")

        async def flush(self):
            pass

        async def end_turn(self):
            pass

        async def packets(self):
            yield b"ogg-chunk"

        async def close(self):
            pass

    class FakeDemux:
        def __init__(self):
            self._pending = []

        def feed(self, _chunk):
            self._pending.append(b"opus-frame")

        def packets(self):
            out, self._pending = self._pending, []
            return out

        def flush(self):
            return []

    class FakeVoiceClient:
        def is_connected(self):
            return True

        def is_playing(self):
            return False

        def stop(self):
            pass

        def play(self, _source, after=None):
            if after:
                after(None)

    async def reply_stream():
        yield "First sentence. Second sentence. "

    monkeypatch.setattr(pipeline_mod, "OggDemuxer", FakeDemux)
    pipeline = pipeline_mod.VoicePipeline(
        TTSConfig(api_key="key", voice_id="voice"),
        lambda *_: None,
        bot_id=999,
    )
    pipeline._voice_client = FakeVoiceClient()
    pipeline._loop = asyncio.get_running_loop()
    monkeypatch.setattr(pipeline, "start_comfort_noise", lambda: None)
    tts = PartiallyFailingTTS()

    spoken, reply_text = await pipeline._speak_stream(reply_stream(), tts, tts.open())

    assert spoken is False
    assert reply_text == "Second sentence."


@pytest.mark.asyncio
async def test_stream_stall_after_audio_does_not_trigger_second_answer(monkeypatch):
    import src.voice.pipeline as pipeline_mod

    monkeypatch.setattr(pipeline_mod, "_HAS_GROQ_WHISPER", False)
    monkeypatch.setattr(pipeline_mod, "_HAS_WHISPER", False)

    class WorkingTTS:
        last_error = None

        async def open(self):
            pass

        async def push_text(self, _text):
            pass

        async def flush(self):
            pass

        async def end_turn(self):
            pass

        async def packets(self):
            yield b"ogg-chunk"

        async def close(self):
            pass

    class FakeDemux:
        def feed(self, _chunk):
            pass

        def packets(self):
            return [b"opus-frame"]

        def flush(self):
            return []

    class FakeVoiceClient:
        def is_connected(self):
            return True

        def is_playing(self):
            return False

        def stop(self):
            pass

        def play(self, _source, after=None):
            if after:
                after(None)

    async def stalled_stream():
        yield "First sentence. "
        await asyncio.sleep(10)

    real_wait_for = asyncio.wait_for

    async def fast_wait_for(awaitable, timeout):
        if timeout == 20.0:
            timeout = 0.05
        return await real_wait_for(awaitable, timeout)

    monkeypatch.setattr(pipeline_mod.asyncio, "wait_for", fast_wait_for)
    monkeypatch.setattr(pipeline_mod, "OggDemuxer", FakeDemux)
    pipeline = pipeline_mod.VoicePipeline(
        TTSConfig(api_key="key", voice_id="voice"),
        lambda *_: None,
        bot_id=999,
    )
    pipeline._voice_client = FakeVoiceClient()
    pipeline._loop = asyncio.get_running_loop()
    monkeypatch.setattr(pipeline, "start_comfort_noise", lambda: None)
    tts = WorkingTTS()

    spoken, reply_text = await pipeline._speak_stream(stalled_stream(), tts, tts.open())

    assert spoken is True
    assert reply_text == ""

    class SilentTTS(WorkingTTS):
        async def packets(self):
            if False:
                yield b"unreachable"

    silent = SilentTTS()
    spoken, reply_text = await pipeline._speak_stream(stalled_stream(), silent, silent.open())

    assert spoken is False
    assert reply_text == "First sentence."


class _Perms:
    send_messages = True
    view_channel = True


class _TextChannel:
    def __init__(self, channel_id, name):
        self.id = channel_id
        self.name = name
        self.category = None
        self.last_message_id = None

    def permissions_for(self, _me):
        return _Perms()


class _VoiceChannel:
    def __init__(self, name="lounge", members=None):
        self.name = name
        self.category = None
        self.members = members if members is not None else [
            SimpleNamespace(id=42, bot=False, mention="<@42>")
        ]


class _Guild:
    def __init__(self, channels):
        self.text_channels = channels
        self.me = SimpleNamespace(id=999)


async def _unused_transcript(_user_id, _text):
    return None


def _manager() -> VoiceManager:
    return VoiceManager(
        TTSConfig(api_key="key", voice_id="voice"),
        _unused_transcript,
        bot_id=999,
    )


@pytest.mark.asyncio
async def test_vc_nudge_prefers_living_casual_channel_over_abandoned_vc_chat(monkeypatch):
    channel_nature.clear_cache()
    now = time.time()
    abandoned_vc_chat = _TextChannel(101, "lounge-chat")
    general = _TextChannel(102, "general")
    memes = _TextChannel(103, "memes")
    commands = _TextChannel(104, "bot-commands")
    guild = _Guild([abandoned_vc_chat, general, memes, commands])
    client = SimpleNamespace(last_activity={
        "101": now - 26 * 3600,
        "102": now - 90 * 60,
        "103": now - 10 * 60,
        "104": now - 60,
    })

    async def fake_nature(channel):
        return {"general": "general", "memes": "memes"}.get(channel.name, "general")

    monkeypatch.setattr(channel_nature, "analyze_channel_nature", fake_nature)

    chosen = await _manager()._find_vc_text_channel(client, guild, _VoiceChannel())

    assert chosen is general


@pytest.mark.asyncio
async def test_vc_nudge_skips_utility_nature_and_dead_guild(monkeypatch):
    channel_nature.clear_cache()
    now = time.time()
    utilityish = _TextChannel(201, "the-clubhouse")
    quiet = _TextChannel(202, "general")
    guild = _Guild([utilityish, quiet])
    client = SimpleNamespace(last_activity={
        "201": now - 30 * 60,
        "202": now - 26 * 3600,
    })

    async def fake_nature(channel):
        return "utility" if channel.id == 201 else "general"

    monkeypatch.setattr(channel_nature, "analyze_channel_nature", fake_nature)

    chosen = await _manager()._find_vc_text_channel(client, guild, _VoiceChannel())

    assert chosen is None


@pytest.mark.asyncio
async def test_vc_nudge_skips_channels_invisible_to_vc_members():
    now = time.time()

    class HiddenChannel(_TextChannel):
        def permissions_for(self, who):
            if getattr(who, "id", None) == 999:
                return _Perms()
            return SimpleNamespace(send_messages=False, view_channel=False)

    hidden = HiddenChannel(301, "hidden-active")
    visible = _TextChannel(302, "general")
    guild = _Guild([hidden, visible])
    client = SimpleNamespace(last_activity={
        "301": now - 5 * 60,
        "302": now - 90 * 60,
    })

    chosen = await _manager()._find_vc_text_channel(client, guild, _VoiceChannel())

    assert chosen is visible


@pytest.mark.asyncio
async def test_vc_nudge_mentions_only_member_who_can_read_channel(monkeypatch):
    class PartiallyVisible(_TextChannel):
        def __init__(self):
            super().__init__(303, "general")
            self.sent = []

        def permissions_for(self, who):
            if getattr(who, "id", None) in (999, 43):
                return _Perms()
            return SimpleNamespace(send_messages=False, view_channel=False)

        def typing(self):
            class _Typing:
                async def __aenter__(self):
                    return self

                async def __aexit__(self, *args):
                    return False

            return _Typing()

        async def send(self, message):
            self.sent.append(message)

    hidden_member = SimpleNamespace(id=42, bot=False, mention="<@42>")
    visible_member = SimpleNamespace(id=43, bot=False, mention="<@43>")
    vc = _VoiceChannel(members=[hidden_member, visible_member])
    channel = PartiallyVisible()
    guild = _Guild([channel])
    manager = _manager()

    async def fake_find(_client, _guild, _vc):
        return channel

    monkeypatch.setattr(manager, "_find_vc_text_channel", fake_find)
    monkeypatch.setattr("src.voice.manager.random.uniform", lambda _a, _b: 0)
    await manager._nudge_silent_vc_members(SimpleNamespace(), guild, vc, 120)

    assert len(channel.sent) == 1
    assert "<@43>" in channel.sent[0]
    assert "<@42>" not in channel.sent[0]


@pytest.mark.asyncio
async def test_vc_nudge_uses_cached_casual_channel_after_cached_utility_channels(monkeypatch):
    channel_nature.clear_cache()
    now = time.time()
    channels = [_TextChannel(400 + i, f"utility-{i}") for i in range(4)]
    casual = _TextChannel(410, "general")
    for channel in channels:
        channel_nature.update_nature_cache(str(channel.id), "utility", 10)
    channel_nature.update_nature_cache(str(casual.id), "general", 10)
    guild = _Guild(channels + [casual])
    client = SimpleNamespace(last_activity={
        **{str(c.id): now - 20 * 60 for c in channels},
        str(casual.id): now - 90 * 60,
    })

    async def fail_if_scanned(_channel):
        raise AssertionError("cached channels should not be rescanned")

    monkeypatch.setattr(channel_nature, "analyze_channel_nature", fail_if_scanned)
    chosen = await _manager()._find_vc_text_channel(client, guild, _VoiceChannel())

    assert chosen is casual


@pytest.mark.asyncio
async def test_vc_nudge_ignores_last_message_snowflake_without_human_activity():
    channel_nature.clear_cache()
    bot_posted = _TextChannel(501, "general")
    discord_epoch_ms = 1420070400000
    bot_posted.last_message_id = int((time.time() * 1000 - discord_epoch_ms)) << 22
    guild = _Guild([bot_posted])
    client = SimpleNamespace(last_activity={})

    chosen = await _manager()._find_vc_text_channel(client, guild, _VoiceChannel())

    assert chosen is None


@pytest.mark.asyncio
async def test_audio_backlog_sheds_stale_packets_not_live_speech(monkeypatch):
    import src.voice.pipeline as pipeline_mod

    monkeypatch.setattr(pipeline_mod, "_HAS_GROQ_WHISPER", False)
    monkeypatch.setattr(pipeline_mod, "_HAS_WHISPER", False)
    pipeline = pipeline_mod.VoicePipeline(
        TTSConfig(api_key="key", voice_id="voice"),
        _unused_transcript,
        bot_id=999,
    )

    async def idle_worker(_user_id):
        await asyncio.sleep(3600)

    monkeypatch.setattr(pipeline, "_pkt_worker", idle_worker)
    await pipeline.process_audio(42, bytes([0]))
    q = pipeline._user_pkt_queues[42]
    max_packets = pipeline_mod._PKT_QUEUE_MAX
    for i in range(1, max_packets):
        await pipeline.process_audio(42, bytes([i]))
    assert q.full()

    await pipeline.process_audio(42, b"live-edge")
    drained = []
    while not q.empty():
        drained.append(q.get_nowait())

    assert len(drained) == max_packets - 25 + 1
    assert drained[0] == bytes([25])       # oldest ~0.5s was shed
    assert drained[-1] == b"live-edge"     # current speech survived
    pipeline._user_pkt_workers[42].cancel()
