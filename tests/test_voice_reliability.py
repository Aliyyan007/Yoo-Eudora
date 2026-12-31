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


class _Perms:
    send_messages = True


class _TextChannel:
    def __init__(self, channel_id, name):
        self.id = channel_id
        self.name = name
        self.category = None
        self.last_message_id = None

    def permissions_for(self, _me):
        return _Perms()


class _VoiceChannel:
    def __init__(self, name="lounge"):
        self.name = name
        self.category = None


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
