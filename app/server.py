from __future__ import annotations

import json
import logging
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.asr import build_asr_provider
from app.config import settings
from app.pipeline import BIN_AUDIO_IN, BIN_VIDEO_IN, VoiceAgentSession
from app.tts import build_tts_provider
from app.vad import StreamingVAD, build_detector
from app.visual_buffer import DynamicVisualBuffer
from app.vlm import (
    GeminiStreamProvider,
    MockStreamProvider,
    OpenAICompatStreamProvider,
    VLMProvider,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = BASE_DIR / "static"

app = FastAPI(title="Real-Time Multimodal Voice Agent", version="1.0.0")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

# Shared model singletons loaded once at startup for zero per-turn cold start
_vad_detector, _vad_backend = build_detector(settings.models_dir, settings.sample_rate)
_asr_provider, _asr_backend = build_asr_provider(
    settings.asr_provider,
    model_name=settings.asr_model,
    device=settings.asr_device,
    sample_rate=settings.sample_rate,
)
_tts_provider, _tts_backend = build_tts_provider(
    settings.tts_provider, settings.models_dir, settings.piper_voice
)


def create_vlm_provider(provider_override: str | None = None) -> tuple[VLMProvider, str]:
    choice = (provider_override or settings.vlm_provider).lower()
    if choice == "gemini" and settings.gemini_api_key:
        return (
            GeminiStreamProvider(
                api_key=settings.gemini_api_key,
                model=settings.gemini_model,
                vertex_express=settings.use_vertex_express,
                sample_rate=settings.sample_rate,
            ),
            f"gemini:{settings.gemini_model}",
        )
    if choice == "openai_compat":
        return (
            OpenAICompatStreamProvider(
                base_url=settings.openai_base_url,
                model=settings.openai_model,
                api_key=settings.openai_api_key,
                sample_rate=settings.sample_rate,
            ),
            f"openai_compat:{settings.openai_model}",
        )
    if choice == "gemini" and not settings.gemini_api_key:
        logger.warning("GEMINI_API_KEY not set; falling back to MockStreamProvider")
    return MockStreamProvider(), "mock_vlm"


_vlm_provider, _vlm_backend = create_vlm_provider()


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/health")
async def health() -> JSONResponse:
    return JSONResponse(
        {
            "status": "ok",
            "vad_backend": _vad_backend,
            "asr_backend": _asr_backend,
            "vlm_backend": _vlm_backend,
            "tts_backend": _tts_backend,
            "tts_sample_rate": _tts_provider.sample_rate,
        }
    )


@app.websocket("/ws/stream")
async def stream_endpoint(ws: WebSocket) -> None:
    await ws.accept()
    mode = ws.query_params.get("mode")
    vlm, vlm_name = (
        create_vlm_provider(mode) if mode else (_vlm_provider, _vlm_backend)
    )

    vad = StreamingVAD(
        detector=_vad_detector,
        sample_rate=settings.sample_rate,
        chunk_samples=settings.vad_chunk_samples,
        threshold=settings.vad_threshold,
        silence_ms=settings.vad_silence_ms,
        min_speech_ms=settings.vad_min_speech_ms,
        pre_roll_ms=settings.vad_pre_roll_ms,
        barge_in_min_speech_ms=settings.barge_in_min_speech_ms,
    )
    _vad_detector.reset()

    visual_buffer = DynamicVisualBuffer(
        max_frames=settings.visual_buffer_max_frames,
        diff_threshold=settings.visual_diff_threshold,
        heartbeat_sec=settings.visual_heartbeat_sec,
        max_keyframes_per_turn=settings.visual_max_keyframes,
        target_width=settings.visual_target_width,
        jpeg_quality=settings.visual_jpeg_quality,
    )

    async def send_json(payload: dict) -> None:
        await ws.send_text(json.dumps(payload))

    async def send_bytes(payload: bytes) -> None:
        await ws.send_bytes(payload)

    session = VoiceAgentSession(
        vad=vad,
        visual_buffer=visual_buffer,
        vlm=vlm,
        tts=_tts_provider,
        send_json=send_json,
        send_bytes=send_bytes,
        asr=_asr_provider,
        use_asr_for_all_vlms=settings.asr_for_gemini,
        sample_rate=settings.sample_rate,
        max_history_turns=settings.max_history_turns,
        first_chunk_min_words=settings.tts_first_chunk_min_words,
        first_chunk_max_words=settings.tts_first_chunk_max_words,
    )

    await send_json(
        {
            "type": "session_ready",
            "vad_backend": _vad_backend,
            "asr_backend": _asr_backend,
            "vlm_backend": vlm_name,
            "tts_backend": _tts_backend,
            "tts_sample_rate": _tts_provider.sample_rate,
        }
    )

    try:
        while True:
            msg = await ws.receive()
            if msg["type"] == "websocket.disconnect":
                break

            if "bytes" in msg and msg["bytes"]:
                raw = msg["bytes"]
                kind = raw[0]
                payload = raw[1:]
                if kind == BIN_AUDIO_IN:
                    await session.handle_audio_chunk(payload)
                elif kind == BIN_VIDEO_IN:
                    await session.handle_video_frame(payload)
            elif "text" in msg and msg["text"]:
                data = json.loads(msg["text"])
                msg_type = data.get("type")
                if msg_type == "text_prompt" and data.get("text"):
                    await session.handle_text_prompt(str(data["text"]))
                elif msg_type == "ping":
                    await send_json({"type": "pong", "client_ts": data.get("client_ts")})
                elif msg_type == "flush_vad":
                    for ev in vad.flush():
                        if ev.kind == "speech_end":
                            await session.start_turn(
                                pcm_bytes=ev.pcm_bytes,
                                speech_duration_ms=ev.duration_ms,
                                t_speech_end_ns=ev.timestamp_ns,
                            )
                elif msg_type == "reset":
                    await session.cancel_active_turn(0)
                    session.history.clear()
                    visual_buffer.clear()
                    vad.reset()
                    await send_json({"type": "reset_ack"})
    except WebSocketDisconnect:
        pass
    finally:
        await session.close()
