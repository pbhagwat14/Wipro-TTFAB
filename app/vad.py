from __future__ import annotations

import io
import logging
import time
import wave
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

logger = logging.getLogger(__name__)


def pcm16_to_wav_bytes(pcm_bytes: bytes, sample_rate: int = 16000) -> bytes:
    """Wrap raw 16-bit mono PCM bytes in an in-memory WAV container."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)
    return buf.getvalue()


@dataclass(slots=True)
class VADEvent:
    """Event emitted by the streaming Voice Activity Detector."""

    kind: str  # "speech_start" | "speech_end" | "barge_in"
    timestamp_ns: int
    prob: float = 0.0
    pcm_bytes: bytes = b""
    duration_ms: float = 0.0


class SpeechDetector(Protocol):
    """Protocol for frame-level speech probability detectors."""

    def reset(self) -> None: ...
    def probability(self, chunk_f32: np.ndarray) -> float: ...


class SileroONNXDetector:
    """CPU-optimized Silero VAD running directly on ONNX Runtime (no PyTorch needed)."""

    def __init__(self, model_path: Path, sample_rate: int = 16000) -> None:
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = 1
        self._session = ort.InferenceSession(
            str(model_path), opts, providers=["CPUExecutionProvider"]
        )
        self._sr = np.array(sample_rate, dtype=np.int64)
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros((1, 64), dtype=np.float32)

    def reset(self) -> None:
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros((1, 64), dtype=np.float32)

    def probability(self, chunk_f32: np.ndarray) -> float:
        audio = chunk_f32.reshape(1, -1).astype(np.float32, copy=False)
        inp = np.concatenate([self._context, audio], axis=1)
        self._context = audio[:, -64:]
        out, self._state = self._session.run(
            None, {"input": inp, "state": self._state, "sr": self._sr}
        )
        return float(out.item())


class EnergyFallbackDetector:
    """Lightweight adaptive RMS energy detector used if ONNX model is unavailable."""

    def __init__(self, base_rms: float = 0.015) -> None:
        self._noise_floor = base_rms

    def reset(self) -> None:
        self._noise_floor = 0.015

    def probability(self, chunk_f32: np.ndarray) -> float:
        rms = float(np.sqrt(np.mean(np.square(chunk_f32))))
        if rms < self._noise_floor * 1.5:
            self._noise_floor = 0.95 * self._noise_floor + 0.05 * max(rms, 0.005)
        ratio = rms / max(self._noise_floor, 0.005)
        # Map SNR-like ratio smoothly to [0, 1]
        return float(np.clip((ratio - 1.5) / 3.0, 0.0, 1.0))


def build_detector(models_dir: Path, sample_rate: int = 16000) -> tuple[SpeechDetector, str]:
    """Load Silero ONNX if available, otherwise fall back to adaptive energy VAD."""
    onnx_path = models_dir / "silero_vad.onnx"
    if onnx_path.exists():
        try:
            detector = SileroONNXDetector(onnx_path, sample_rate=sample_rate)
            logger.info("Loaded Silero VAD ONNX model from %s", onnx_path)
            return detector, "silero_onnx"
        except Exception as exc:
            logger.warning("Failed to load Silero ONNX (%s); using energy fallback", exc)
    else:
        logger.warning("Silero ONNX model not found at %s; using energy fallback", onnx_path)
    return EnergyFallbackDetector(), "energy_fallback"


class StreamingVAD:
    """Stateful streaming VAD with pre-roll buffering, endpointing, and barge-in detection."""

    def __init__(
        self,
        detector: SpeechDetector,
        sample_rate: int = 16000,
        chunk_samples: int = 512,
        threshold: float = 0.5,
        silence_ms: int = 180,
        min_speech_ms: int = 160,
        pre_roll_ms: int = 160,
        barge_in_min_speech_ms: int = 96,
    ) -> None:
        self.detector = detector
        self.sample_rate = sample_rate
        self.chunk_samples = chunk_samples
        self.chunk_bytes = chunk_samples * 2  # int16
        self.chunk_ms = (chunk_samples / sample_rate) * 1000.0
        self.threshold = threshold

        self.silence_chunks_needed = max(1, round(silence_ms / self.chunk_ms))
        self.min_speech_chunks = max(1, round(min_speech_ms / self.chunk_ms))
        self.barge_in_chunks_needed = max(1, round(barge_in_min_speech_ms / self.chunk_ms))
        pre_roll_chunks = max(1, round(pre_roll_ms / self.chunk_ms))

        self._raw_buffer = bytearray()
        self._pre_roll: deque[bytes] = deque(maxlen=pre_roll_chunks)
        self._speech_frames: list[bytes] = []
        self._in_speech = False
        self._consecutive_speech = 0
        self._consecutive_silence = 0
        self._speech_start_ns = 0
        self._barge_in_emitted = False
        self.last_prob = 0.0

    def reset(self) -> None:
        self.detector.reset()
        self._raw_buffer.clear()
        self._pre_roll.clear()
        self._speech_frames.clear()
        self._in_speech = False
        self._consecutive_speech = 0
        self._consecutive_silence = 0
        self._speech_start_ns = 0
        self._barge_in_emitted = False
        self.last_prob = 0.0

    @property
    def is_speaking(self) -> bool:
        return self._in_speech

    def process_pcm16(
        self, pcm_bytes: bytes, agent_is_speaking: bool = False
    ) -> list[VADEvent]:
        """Ingest arbitrary-length 16kHz int16 mono PCM bytes and emit VAD events."""
        self._raw_buffer.extend(pcm_bytes)
        events: list[VADEvent] = []

        while len(self._raw_buffer) >= self.chunk_bytes:
            chunk = bytes(self._raw_buffer[: self.chunk_bytes])
            del self._raw_buffer[: self.chunk_bytes]
            events.extend(self._process_chunk(chunk, agent_is_speaking))

        return events

    def flush(self) -> list[VADEvent]:
        """Force-finalize any active utterance (e.g., end of stream)."""
        if not self._in_speech or not self._speech_frames:
            self._speech_frames.clear()
            self._in_speech = False
            return []
        pcm = b"".join(self._speech_frames)
        dur_ms = (len(pcm) / 2 / self.sample_rate) * 1000.0
        now_ns = time.perf_counter_ns()
        self._speech_frames.clear()
        self._in_speech = False
        self._consecutive_speech = 0
        self._consecutive_silence = 0
        self._barge_in_emitted = False
        return [
            VADEvent(
                kind="speech_end",
                timestamp_ns=now_ns,
                prob=self.last_prob,
                pcm_bytes=pcm,
                duration_ms=dur_ms,
            )
        ]

    def _process_chunk(
        self, chunk_bytes: bytes, agent_is_speaking: bool
    ) -> list[VADEvent]:
        samples = np.frombuffer(chunk_bytes, dtype=np.int16).astype(np.float32) / 32768.0
        prob = self.detector.probability(samples)
        self.last_prob = prob
        now_ns = time.perf_counter_ns()
        is_voice = prob >= self.threshold
        events: list[VADEvent] = []

        if not self._in_speech:
            self._pre_roll.append(chunk_bytes)
            if is_voice:
                self._consecutive_speech += 1
                trigger_chunks = (
                    self.barge_in_chunks_needed if agent_is_speaking else 2
                )
                if self._consecutive_speech >= trigger_chunks:
                    self._in_speech = True
                    self._consecutive_silence = 0
                    self._speech_start_ns = now_ns
                    self._speech_frames = list(self._pre_roll)
                    self._pre_roll.clear()
                    events.append(
                        VADEvent(kind="speech_start", timestamp_ns=now_ns, prob=prob)
                    )
                    if agent_is_speaking and not self._barge_in_emitted:
                        self._barge_in_emitted = True
                        events.append(
                            VADEvent(kind="barge_in", timestamp_ns=now_ns, prob=prob)
                        )
            else:
                self._consecutive_speech = 0
        else:
            self._speech_frames.append(chunk_bytes)
            if is_voice:
                self._consecutive_silence = 0
                if agent_is_speaking and not self._barge_in_emitted:
                    self._barge_in_emitted = True
                    events.append(
                        VADEvent(kind="barge_in", timestamp_ns=now_ns, prob=prob)
                    )
            else:
                self._consecutive_silence += 1
                if self._consecutive_silence >= self.silence_chunks_needed:
                    pcm = b"".join(self._speech_frames)
                    dur_ms = (len(pcm) / 2 / self.sample_rate) * 1000.0
                    min_dur_ms = self.min_speech_chunks * self.chunk_ms
                    self._speech_frames.clear()
                    self._in_speech = False
                    self._consecutive_speech = 0
                    self._consecutive_silence = 0
                    self._barge_in_emitted = False

                    # Ignore tiny spurious clicks shorter than min_speech_ms
                    if dur_ms >= min_dur_ms:
                        events.append(
                            VADEvent(
                                kind="speech_end",
                                timestamp_ns=now_ns,
                                prob=prob,
                                pcm_bytes=pcm,
                                duration_ms=dur_ms,
                            )
                        )

        return events
