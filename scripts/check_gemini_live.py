"""Probe Gemini Multimodal Live WebSocket API (bidiGenerateContent) models and latency."""
from __future__ import annotations

import asyncio
import sys
import time
from pathlib import Path

from google import genai
from google.genai import types

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.config import settings


def list_live_models(client: genai.Client) -> list[str]:
    live_models: list[str] = []
    for m in client.models.list():
        actions = getattr(m, "supported_actions", None) or []
        name = m.name.replace("models/", "")
        if "bidiGenerateContent" in actions or "live" in name.lower() or "omni" in name.lower() or "native-audio" in name.lower():
            live_models.append(f"{name} ({actions})")
    return live_models


async def probe_live_session(api_key: str, model_name: str) -> None:
    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(api_version="v1alpha"),
    )
    config = types.LiveConnectConfig(
        response_modalities=[types.Modality.AUDIO],
    )
    t_conn = time.perf_counter()
    try:
        async with client.aio.live.connect(model=model_name, config=config) as session:
            conn_ms = (time.perf_counter() - t_conn) * 1000.0
            print(f"CONNECTED {model_name} in {conn_ms:.1f} ms", flush=True)

            # Warm test turn
            t0 = time.perf_counter()
            await session.send_client_content(
                turns=types.Content(
                    role="user",
                    parts=[types.Part.from_text(text="Say hello in four words.")],
                ),
                turn_complete=True,
            )
            ttfab = None
            audio_bytes = 0
            async for msg in session.receive():
                sc = getattr(msg, "server_content", None)
                if sc and sc.model_turn:
                    for part in sc.model_turn.parts:
                        if part.inline_data and part.inline_data.data:
                            if ttfab is None:
                                ttfab = (time.perf_counter() - t0) * 1000.0
                            audio_bytes += len(part.inline_data.data)
                if sc and sc.turn_complete:
                    break
            print(
                f"  {model_name} AUDIO TTFAB={ttfab:.1f} ms, bytes={audio_bytes}",
                flush=True,
            )
    except Exception as exc:
        print(f"ERR {model_name}: {str(exc)[:220]}", flush=True)


async def main() -> None:
    sync_client = genai.Client(api_key=settings.gemini_api_key)
    models = list_live_models(sync_client)
    print("Candidate Live/Omni models:", models, flush=True)

    candidates = []
    for entry in models:
        name = entry.split(" ")[0]
        if "bidiGenerateContent" in entry or "omni" in name or "native-audio" in name:
            candidates.append(name)
    if not candidates:
        candidates = ["gemini-2.5-flash-native-audio-preview-12-2025", "gemini-omni-flash-preview"]

    for m in candidates[:4]:
        await probe_live_session(settings.gemini_api_key, m)


if __name__ == "__main__":
    asyncio.run(main())
