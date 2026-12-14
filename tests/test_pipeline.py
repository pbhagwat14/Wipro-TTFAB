from __future__ import annotations

import asyncio
import time
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.pipeline import BIN_AUDIO_IN, BIN_AUDIO_OUT, BIN_VIDEO_IN, VoiceAgentSession
from app.tts import ClauseChunker, MockTTSProvider
from app.vad import EnergyFallbackDetector, StreamingVAD
from app.visual_buffer import DynamicVisualBuffer
from app.vlm import MockStreamProvider


def _make_jpeg(color: tuple[int, int, int], box: bool = True) -> bytes:
    img = np.full((240, 320, 3), 30, dtype=np.uint8)
    if box:
        cv2.rectangle(img, (80, 60), (240, 180), color, -1)
    ok, enc = cv2.imencode(".jpg", img)
    assert ok
    return enc.tobytes()


def _make_tone_pcm(duration_ms: int, amp: float = 0.4, sr: int = 16000) -> bytes:
    n = int(sr * duration_ms / 1000)
    t = np.arange(n, dtype=np.float32) / sr
    sig = amp * np.sin(2.0 * np.pi * 240.0 * t)
    return (sig * 32767.0).astype(np.int16).tobytes()


def test_vad_speech_start_end_and_barge_in() -> None:
    vad = StreamingVAD(
        detector=EnergyFallbackDetector(base_rms=0.01),
        sample_rate=16000,
        chunk_samples=512,
        threshold=0.45,
        silence_ms=160,
        min_speech_ms=128,
        barge_in_min_speech_ms=64,
    )
    # Prime noise floor with silence
    silence = b"\x00" * (512 * 2 * 6)
    assert vad.process_pcm16(silence, agent_is_speaking=False) == []

    # Speech onset + body + trailing silence
    speech = _make_tone_pcm(320, amp=0.5)
    events = vad.process_pcm16(speech, agent_is_speaking=False)
    events += vad.process_pcm16(silence, agent_is_speaking=False)
    kinds = [e.kind for e in events]
    assert "speech_start" in kinds
    assert "speech_end" in kinds
    end_ev = next(e for e in events if e.kind == "speech_end")
    assert len(end_ev.pcm_bytes) > 0

    # Barge-in when agent is speaking
    barge_events = vad.process_pcm16(_make_tone_pcm(160, amp=0.5), agent_is_speaking=True)
    assert any(e.kind == "barge_in" for e in barge_events)


def test_dynamic_visual_buffer_filters_redundant_frames() -> None:
    buf = DynamicVisualBuffer(
        max_frames=10,
        diff_threshold=0.06,
        heartbeat_sec=5.0,
        max_keyframes_per_turn=3,
    )
    f_red = _make_jpeg((0, 0, 220))
    f_blue = _make_jpeg((220, 40, 20))

    kept0, _, reason0 = buf.ingest_jpeg(f_red, timestamp=1.0)
    assert kept0 and reason0 == "initial"

    # Send 9 identical frames -> all should be dropped
    for i in range(9):
        kept, _, _ = buf.ingest_jpeg(f_red, timestamp=1.2 + i * 0.2)
        assert not kept

    # Significant visual change -> should be kept
    kept_change, score, reason_c = buf.ingest_jpeg(f_blue, timestamp=3.2)
    assert kept_change and reason_c == "motion" and score >= 0.06

    assert buf.stats.frames_received == 11
    assert buf.stats.frames_kept == 2
    assert buf.stats.drop_ratio_pct > 80.0

    keyframes = buf.get_keyframes_for_turn(window_sec=10.0, now=3.5)
    assert len(keyframes) == 2


def test_clause_chunker_flushes_early_for_low_ttfab() -> None:
    chunker = ClauseChunker(first_min_words=4, first_max_words=8)
    deltas = ["The ", "cube ", "in ", "your ", "hand ", "is ", "bright ", "red."]
    out: list[str] = []
    for d in deltas:
        out.extend(chunker.push(d))
    tail = chunker.flush()
    if tail:
        out.append(tail)
    # Must emit at least an early first clause before waiting for the end
    assert len(out) >= 1
    assert " ".join(out).startswith("The cube in your hand")


@pytest.mark.asyncio
async def test_pipeline_ttfab_and_barge_in_under_budget() -> None:
    sent_json: list[dict] = []
    sent_bytes: list[bytes] = []

    async def send_json(d: dict) -> None:
        sent_json.append(d)

    async def send_bytes(b: bytes) -> None:
        sent_bytes.append(b)

    vad = StreamingVAD(EnergyFallbackDetector(), threshold=0.45, silence_ms=128, min_speech_ms=96)
    vbuf = DynamicVisualBuffer()
    vbuf.ingest_jpeg(_make_jpeg((0, 200, 0)))

    session = VoiceAgentSession(
        vad=vad,
        visual_buffer=vbuf,
        vlm=MockStreamProvider(ttft_ms=30.0, token_delay_ms=8.0),
        tts=MockTTSProvider(synth_delay_ms=10.0),
        send_json=send_json,
        send_bytes=send_bytes,
    )

    await session.start_turn(
        pcm_bytes=b"",
        speech_duration_ms=500.0,
        t_speech_end_ns=time.perf_counter_ns(),
        prompt_override="What do you see?",
    )
    # Wait for turn to finish
    await asyncio.sleep(0.6)
    assert any(m.get("type") == "ttfab" for m in sent_json)
    ttfab_msg = next(m for m in sent_json if m.get("type") == "ttfab")
    assert ttfab_msg["ttfab_ms"] < 500.0
    assert len(sent_bytes) > 0

    # Test instantaneous barge-in cancellation (<150ms)
    await session.start_turn(
        pcm_bytes=b"",
        speech_duration_ms=500.0,
        t_speech_end_ns=time.perf_counter_ns(),
        prompt_override="Explain in detail.",
    )
    await asyncio.sleep(0.08)
    cancel_ms = await session.cancel_active_turn(time.perf_counter_ns())
    assert cancel_ms < 150.0
    await session.close()


def test_websocket_end_to_end_mock_mode() -> None:
    from app.server import app

    client = TestClient(app)
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"

    with client.websocket_connect("/ws/stream?mode=mock") as ws:
        ready = ws.receive_json()
        assert ready["type"] == "session_ready"
        assert ready["vlm_backend"] == "mock_vlm"

        # Send a video frame + text prompt
        ws.send_bytes(bytes([BIN_VIDEO_IN]) + _make_jpeg((10, 10, 240)))
        ws.send_json({"type": "text_prompt", "text": "What color is the box?"})

        got_audio = False
        got_turn_end = False
        for _ in range(500):
            msg = ws.receive()
            if "bytes" in msg and msg["bytes"]:
                if msg["bytes"][0] == BIN_AUDIO_OUT:
                    got_audio = True
            elif "text" in msg and msg["text"]:
                if '"type": "turn_end"' in msg["text"] or '"type":"turn_end"' in msg["text"]:
                    got_turn_end = True
                    break
        assert got_audio
        assert got_turn_end


@pytest.mark.asyncio
async def test_pipeline_with_local_asr_for_text_vlm() -> None:
    class _FakeASR:
        async def transcribe_pcm16(self, pcm_bytes: bytes) -> tuple[str, float]:
            return "What color is the cube?", 18.5

    class _FakeTextVLM(MockStreamProvider):
        requires_text_asr = True
        last_prompt: str | None = None

        async def stream_response(
            self, pcm_bytes, keyframes_jpeg, history, cancel_event, prompt_override=None
        ):
            self.last_prompt = prompt_override
            async for tok in super().stream_response(
                pcm_bytes, keyframes_jpeg, history, cancel_event, prompt_override
            ):
                yield tok

    sent_json: list[dict] = []
    sent_bytes: list[bytes] = []

    async def send_json(d: dict) -> None:
        sent_json.append(d)

    async def send_bytes(b: bytes) -> None:
        sent_bytes.append(b)

    vlm = _FakeTextVLM(ttft_ms=20.0, token_delay_ms=5.0)
    vbuf = DynamicVisualBuffer()
    vbuf.ingest_jpeg(_make_jpeg((0, 0, 220)))

    session = VoiceAgentSession(
        vad=StreamingVAD(EnergyFallbackDetector()),
        visual_buffer=vbuf,
        vlm=vlm,
        tts=MockTTSProvider(synth_delay_ms=10.0),
        send_json=send_json,
        send_bytes=send_bytes,
        asr=_FakeASR(),
    )

    await session.start_turn(
        pcm_bytes=_make_tone_pcm(200),
        speech_duration_ms=200.0,
        t_speech_end_ns=time.perf_counter_ns(),
    )
    assert session._active_turn_task is not None
    await asyncio.wait_for(session._active_turn_task, timeout=3.0)

    assert vlm.last_prompt == "What color is the cube?"
    transcript_msgs = [m for m in sent_json if m.get("type") == "user_transcript"]
    assert len(transcript_msgs) == 1
    assert transcript_msgs[0]["asr_ms"] == 18.5
    turn_ends = [m for m in sent_json if m.get("type") == "turn_end"]
    assert len(turn_ends) == 1 and turn_ends[0]["asr_ms"] == 18.5
    await session.close()
