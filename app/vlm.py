from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Protocol

from app.vad import pcm16_to_wav_bytes

logger = logging.getLogger(__name__)

SYSTEM_INSTRUCTION = (
    "You are a real-time multimodal voice assistant observing the user through a live webcam "
    "and listening to their microphone. Respond naturally in concise spoken English "
    "(1 to 3 short sentences, no markdown formatting, no bullet points, no emojis). "
    "Start immediately with the direct answer so voice playback begins fast. "
    "Use the provided recent camera keyframes to answer visual questions accurately."
)


@dataclass(slots=True)
class TurnRecord:
    """Compact conversation turn retained in multi-turn memory (without stale video frames)."""

    user_wav_bytes: bytes | None
    user_text: str | None
    assistant_text: str


class VLMProvider(Protocol):
    """Streaming multimodal VLM provider interface."""

    async def stream_response(
        self,
        pcm_bytes: bytes,
        keyframes_jpeg: list[bytes],
        history: list[TurnRecord],
        cancel_event: asyncio.Event,
        prompt_override: str | None = None,
    ) -> AsyncIterator[str]: ...


class GeminiStreamProvider:
    """Low-latency streaming Gemini provider supporting AI Studio & Vertex Express keys."""

    requires_text_asr: bool = False

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-3.5-flash-lite",
        vertex_express: bool = False,
        sample_rate: int = 16000,
    ) -> None:
        from google import genai
        from google.genai import types

        self.model = model
        self.sample_rate = sample_rate
        self.vertex_express = vertex_express
        self.client = genai.Client(
            vertexai=vertex_express,
            api_key=api_key,
            http_options=types.HttpOptions(
                timeout=20000,
                retry_options=types.HttpRetryOptions(attempts=1),
            ),
        )

    async def stream_response(
        self,
        pcm_bytes: bytes,
        keyframes_jpeg: list[bytes],
        history: list[TurnRecord],
        cancel_event: asyncio.Event,
        prompt_override: str | None = None,
    ) -> AsyncIterator[str]:
        from google.genai import types

        contents: list[types.Content] = []
        # Replay compact multi-turn conversational context (text/audio only, no old frames)
        for turn in history:
            user_parts: list[types.Part] = []
            if turn.user_text:
                user_parts.append(types.Part.from_text(text=turn.user_text))
            elif turn.user_wav_bytes:
                user_parts.append(
                    types.Part.from_bytes(data=turn.user_wav_bytes, mime_type="audio/wav")
                )
            if user_parts:
                contents.append(types.Content(role="user", parts=user_parts))
            if turn.assistant_text:
                contents.append(
                    types.Content(
                        role="model",
                        parts=[types.Part.from_text(text=turn.assistant_text)],
                    )
                )

        # Current turn: deduplicated keyframes + current utterance audio (or text override)
        current_parts: list[types.Part] = []
        for frame in keyframes_jpeg:
            current_parts.append(types.Part.from_bytes(data=frame, mime_type="image/jpeg"))

        if prompt_override:
            current_parts.append(types.Part.from_text(text=prompt_override))
        elif pcm_bytes:
            wav_bytes = pcm16_to_wav_bytes(pcm_bytes, sample_rate=self.sample_rate)
            current_parts.append(types.Part.from_bytes(data=wav_bytes, mime_type="audio/wav"))
            current_parts.append(
                types.Part.from_text(
                    text="Listen to the user's audio and respond directly using the camera frames if relevant."
                )
            )
        else:
            current_parts.append(types.Part.from_text(text="Describe what you see briefly."))

        contents.append(types.Content(role="user", parts=current_parts))

        config_kwargs: dict = {
            "system_instruction": SYSTEM_INSTRUCTION,
            "temperature": 0.4,
            "max_output_tokens": 180,
            "automatic_function_calling": types.AutomaticFunctionCallingConfig(
                disable=True
            ),
        }
        if "2.5" in self.model:
            config_kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=0)
        elif "3." in self.model or "3-" in self.model:
            config_kwargs["thinking_config"] = types.ThinkingConfig(thinking_level="MINIMAL")

        config = types.GenerateContentConfig(**config_kwargs)

        stream = await self.client.aio.models.generate_content_stream(
            model=self.model,
            contents=contents,
            config=config,
        )

        async for chunk in stream:
            if cancel_event.is_set():
                break
            text = getattr(chunk, "text", None)
            if text:
                yield text


class MockStreamProvider:
    """Deterministic low-latency mock VLM for offline benchmarking and tests."""

    requires_text_asr: bool = False

    def __init__(self, ttft_ms: float = 65.0, token_delay_ms: float = 10.0) -> None:
        self.ttft_ms = ttft_ms
        self.token_delay_ms = token_delay_ms

    async def stream_response(
        self,
        pcm_bytes: bytes,
        keyframes_jpeg: list[bytes],
        history: list[TurnRecord],
        cancel_event: asyncio.Event,
        prompt_override: str | None = None,
    ) -> AsyncIterator[str]:
        await asyncio.sleep(self.ttft_ms / 1000.0)
        if cancel_event.is_set():
            return

        turn_num = len(history) + 1
        n_frames = len(keyframes_jpeg)
        if prompt_override:
            reply = (
                f"Turn {turn_num}, I received {n_frames} filtered keyframes. "
                f"Responding quickly to your request now, and staying ready if you interrupt."
            )
        else:
            reply = (
                f"I can see {n_frames} distinct keyframes from your camera on turn {turn_num}. "
                f"Audio streaming is active and ready for real-time follow-up questions."
            )

        words = reply.split(" ")
        for idx, word in enumerate(words):
            if cancel_event.is_set():
                return
            token = word if idx == 0 else f" {word}"
            yield token
            await asyncio.sleep(self.token_delay_ms / 1000.0)


class OpenAICompatStreamProvider:
    """Streaming VLM provider for local GPU servers (vLLM / SGLang / Ollama / LMDeploy)."""

    requires_text_asr: bool = True

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str = "local",
        sample_rate: int = 16000,
    ) -> None:
        import httpx

        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.sample_rate = sample_rate
        # Persistent HTTP keep-alive client eliminates per-turn TCP handshake overhead
        self._client = httpx.AsyncClient(
            timeout=20.0,
            limits=httpx.Limits(max_keepalive_connections=4, max_connections=8),
        )

    async def stream_response(
        self,
        pcm_bytes: bytes,
        keyframes_jpeg: list[bytes],
        history: list[TurnRecord],
        cancel_event: asyncio.Event,
        prompt_override: str | None = None,
    ) -> AsyncIterator[str]:
        import base64
        import json

        messages: list[dict] = [{"role": "system", "content": SYSTEM_INSTRUCTION}]
        for turn in history:
            if turn.user_text:
                messages.append({"role": "user", "content": turn.user_text})
            if turn.assistant_text:
                messages.append({"role": "assistant", "content": turn.assistant_text})

        user_content: list[dict] = []
        for frame in keyframes_jpeg:
            b64 = base64.b64encode(frame).decode("ascii")
            user_content.append(
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}}
            )
        prompt = prompt_override or "Describe what you see briefly and answer the user."
        user_content.append({"type": "text", "text": prompt})
        messages.append({"role": "user", "content": user_content})

        headers = {"Authorization": f"Bearer {self.api_key}"}
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": True,
            "temperature": 0.4,
            "max_tokens": 160,
        }

        async with self._client.stream(
            "POST", f"{self.base_url}/chat/completions", json=payload, headers=headers
        ) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if cancel_event.is_set():
                    break
                if not line.startswith("data: "):
                    continue
                data_str = line[6:].strip()
                if data_str == "[DONE]":
                    break
                chunk = json.loads(data_str)
                choices = chunk.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta", {}).get("content")
                if delta:
                    yield delta
