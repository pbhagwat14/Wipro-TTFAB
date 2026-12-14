from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Protocol

import numpy as np

logger = logging.getLogger(__name__)

_SPLIT_PUNCT = re.compile(r"([.!?]+|\s*[,;:\u2014]\s+)")


class ClauseChunker:
    """Buffers streaming VLM text deltas and flushes early clauses for low-latency TTS."""

    def __init__(self, first_min_words: int = 4, first_max_words: int = 8) -> None:
        self.first_min_words = first_min_words
        self.first_max_words = first_max_words
        self._buf = ""
        self._emitted_first = False

    def push(self, delta: str) -> list[str]:
        """Push a streamed token delta and return zero or more ready-to-speak chunks."""
        self._buf += delta
        chunks: list[str] = []

        while True:
            stripped = self._buf.lstrip()
            if not stripped:
                self._buf = ""
                break

            # 1. Always flush on strong sentence boundary (. ! ?)
            sent_match = re.search(r"^(.+?[.!?])(?:\s+(.*)|$)", stripped, re.DOTALL)
            if sent_match:
                chunk = sent_match.group(1).strip()
                rest = sent_match.group(2) or ""
                if chunk:
                    chunks.append(chunk)
                    self._emitted_first = True
                self._buf = rest
                continue

            words = stripped.split()
            # 2. For the very first chunk, flush aggressively on comma/pause or max word cap
            if not self._emitted_first:
                pause_match = re.search(
                    r"^(.+?[,;:\u2014])(?:\s+(.*)|$)", stripped, re.DOTALL
                )
                if pause_match and len(pause_match.group(1).split()) >= 2:
                    chunk = pause_match.group(1).strip()
                    self._buf = pause_match.group(2) or ""
                    chunks.append(chunk)
                    self._emitted_first = True
                    continue

                if len(words) >= self.first_max_words and self._buf.endswith((" ", "\n")):
                    chunk = " ".join(words[: self.first_max_words])
                    self._buf = " ".join(words[self.first_max_words :])
                    chunks.append(chunk)
                    self._emitted_first = True
                    continue

                # Also flush if we reached min words and see a natural trailing space after >=5 words
                if len(words) >= self.first_min_words + 1 and self._buf.endswith(" "):
                    chunk = stripped.strip()
                    self._buf = ""
                    chunks.append(chunk)
                    self._emitted_first = True
                    continue

            # 3. For subsequent chunks, flush at clause commas once >= 6 words
            else:
                pause_match = re.search(
                    r"^(.+?[,;:\u2014])(?:\s+(.*)|$)", stripped, re.DOTALL
                )
                if pause_match and len(pause_match.group(1).split()) >= 6:
                    chunk = pause_match.group(1).strip()
                    self._buf = pause_match.group(2) or ""
                    chunks.append(chunk)
                    continue

            break

        return chunks

    def flush(self) -> str | None:
        text = self._buf.strip()
        self._buf = ""
        return text if text else None


class TTSProvider(Protocol):
    """Streaming Text-to-Speech provider interface."""

    sample_rate: int

    async def synthesize_stream(
        self, text: str, cancel_event: asyncio.Event
    ) -> AsyncIterator[bytes]: ...


class PiperTTSProvider:
    """Ultra-low-latency local CPU streaming TTS via Piper ONNX."""

    def __init__(self, model_path: Path) -> None:
        import json
        import onnxruntime as ort

        try:
            from piper_tts import PiperVoice
            from piper_tts.config import PiperConfig
            from piper_tts.voice import ESPEAK_DATA_DIR

            cfg_path = Path(f"{model_path}.json")
            config_dict = json.loads(cfg_path.read_text(encoding="utf-8"))
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 2
            opts.inter_op_num_threads = 1
            session = ort.InferenceSession(
                str(model_path),
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )
            self._voice = PiperVoice(
                config=PiperConfig.from_dict(config_dict),
                session=session,
                espeak_data_dir=Path(ESPEAK_DATA_DIR),
                download_dir=model_path.parent,
            )
        except Exception:
            try:
                from piper_tts import PiperVoice
            except ImportError:
                from piper import PiperVoice
            self._voice = PiperVoice.load(str(model_path))

        self.sample_rate = int(self._voice.config.sample_rate)
        # Warm up espeak phonemizer + ONNX session so turn 1 has zero cold start
        list(self._voice.synthesize("Ready."))
        logger.info("Loaded Piper voice %s (sample_rate=%d)", model_path, self.sample_rate)

    async def synthesize_stream(
        self, text: str, cancel_event: asyncio.Event
    ) -> AsyncIterator[bytes]:
        cleaned = text.strip()
        if not cleaned or cancel_event.is_set():
            return

        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[bytes | None] = asyncio.Queue()

        def _worker() -> None:
            try:
                for audio_chunk in self._voice.synthesize(cleaned):
                    if cancel_event.is_set():
                        break
                    pcm = audio_chunk.audio_int16_bytes
                    if pcm:
                        # Slice large sentence buffers into ~40ms frames for smooth playback & instant barge-in
                        frame_bytes = int(self.sample_rate * 0.04) * 2
                        for i in range(0, len(pcm), frame_bytes):
                            if cancel_event.is_set():
                                break
                            loop.call_soon_threadsafe(queue.put_nowait, pcm[i : i + frame_bytes])
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, None)

        task = asyncio.create_task(asyncio.to_thread(_worker))
        try:
            while True:
                if cancel_event.is_set():
                    break
                chunk = await queue.get()
                if chunk is None:
                    break
                yield chunk
        finally:
            if not task.done():
                await asyncio.gather(task, return_exceptions=True)


class MockTTSProvider:
    """Fast synthetic PCM tone provider for offline tests without Piper voice weights."""

    def __init__(self, sample_rate: int = 16000, synth_delay_ms: float = 15.0) -> None:
        self.sample_rate = sample_rate
        self.synth_delay_ms = synth_delay_ms

    async def synthesize_stream(
        self, text: str, cancel_event: asyncio.Event
    ) -> AsyncIterator[bytes]:
        if not text.strip() or cancel_event.is_set():
            return
        await asyncio.sleep(self.synth_delay_ms / 1000.0)
        if cancel_event.is_set():
            return
        # ~60ms per word in 40ms frames
        words = max(1, len(text.split()))
        total_ms = min(1500, words * 90)
        chunk_samples = int(self.sample_rate * 0.04)
        n_chunks = max(2, total_ms // 40)
        t = np.arange(chunk_samples, dtype=np.float32) / self.sample_rate
        pcm = (np.sin(2.0 * np.pi * 220.0 * t) * 0.15 * 32767.0).astype(np.int16).tobytes()
        for _ in range(n_chunks):
            if cancel_event.is_set():
                return
            yield pcm
            await asyncio.sleep(0.01)


def build_tts_provider(provider_name: str, models_dir: Path, voice_name: str) -> tuple[TTSProvider, str]:
    """Instantiate configured TTS provider with safe fallback if model weights aren't present."""
    if provider_name.lower() == "piper":
        onnx_path = models_dir / f"{voice_name}.onnx"
        if onnx_path.exists():
            try:
                return PiperTTSProvider(onnx_path), f"piper:{voice_name}"
            except Exception as exc:
                logger.warning("Failed to load Piper voice (%s); falling back to mock TTS", exc)
        else:
            logger.warning("Piper model %s not found; falling back to mock TTS", onnx_path)
    return MockTTSProvider(), "mock_tts"
