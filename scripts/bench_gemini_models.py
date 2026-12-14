"""Quick latency comparison across available Gemini Flash Lite models."""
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


async def bench_model(client: genai.Client, model_name: str, cfg: types.GenerateContentConfig) -> None:
    try:
        ttfts: list[float] = []
        totals: list[float] = []
        sample_text = ""
        for _ in range(3):
            t0 = time.perf_counter()
            ttft = None
            parts: list[str] = []
            stream = await client.aio.models.generate_content_stream(
                model=model_name,
                contents="Say hello in five words.",
                config=cfg,
            )
            async for ch in stream:
                if ttft is None:
                    ttft = (time.perf_counter() - t0) * 1000.0
                if ch.text:
                    parts.append(ch.text)
            ttfts.append(round(ttft or 0.0, 1))
            totals.append(round((time.perf_counter() - t0) * 1000.0, 1))
            sample_text = "".join(parts).strip()
        print(f"OK   {model_name:24s} TTFT={ttfts} Total={totals} Text={sample_text!r}", flush=True)
    except Exception as exc:
        print(f"ERR  {model_name:24s} {str(exc)[:180]}", flush=True)


async def main() -> None:
    client = genai.Client(
        vertexai=settings.use_vertex_express,
        api_key=settings.gemini_api_key,
        http_options=types.HttpOptions(
            timeout=15000,
            retry_options=types.HttpRetryOptions(attempts=1),
        ),
    )
    await bench_model(
        client,
        "gemini-2.5-flash-lite",
        types.GenerateContentConfig(
            temperature=0.2,
            max_output_tokens=60,
            thinking_config=types.ThinkingConfig(thinking_budget=0),
        ),
    )
    await bench_model(
        client,
        "gemini-3.1-flash-lite",
        types.GenerateContentConfig(
            temperature=0.2,
            max_output_tokens=60,
            thinking_config=types.ThinkingConfig(thinking_level="MINIMAL"),
        ),
    )
    await bench_model(
        client,
        "gemini-3.5-flash-lite",
        types.GenerateContentConfig(
            temperature=0.2,
            max_output_tokens=60,
            thinking_config=types.ThinkingConfig(thinking_level="MINIMAL"),
        ),
    )
    await bench_model(
        client,
        "gemini-3.5-flash",
        types.GenerateContentConfig(
            temperature=0.2,
            max_output_tokens=60,
            thinking_config=types.ThinkingConfig(thinking_level="MINIMAL"),
        ),
    )


if __name__ == "__main__":
    asyncio.run(main())
