from __future__ import annotations

import asyncio
import logging
import os
import time
from typing import Protocol

import numpy as np

logger = logging.getLogger(__name__)


class ASRProvider(Protocol):
    """In-memory speech-to-text provider for raw 16kHz mono PCM16 utterances."""

    async def transcribe_pcm16(self, pcm_bytes: bytes) -> tuple[str, float]: ...


def _detect_cuda_available() -> bool:
    try:
        import ctranslate2

        return ctranslate2.get_cuda_device_count() > 0
    except Exception:
        return False


class FasterWhisperASR:
    """Low-latency in-memory Whisper ASR using CTranslate2 (CUDA float16 on L40S)."""

    def __init__(
        self,
        model_name: str = "base.en",
        device: str = "auto",
        sample_rate: int = 16000,
    ) -> None:
        os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "5")
        os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "15")
        from faster_whisper import WhisperModel

        candidates = (
            [("cuda", "float16"), ("cpu", "int8")]
            if device == "auto" and _detect_cuda_available()
            else [(device if device != "auto" else "cpu", "float16" if device == "cuda" else "int8")]
        )
        warmup_audio = np.zeros(sample_rate // 2, dtype=np.float32)

        last_exc: Exception | None = None
        for dev, ctype in candidates:
            for local_only in (True, False):
                try:
                    logger.info(
                        "Initializing Faster-Whisper '%s' on %s (%s, local_only=%s)...",
                        model_name,
                        dev,
                        ctype,
                        local_only,
                    )
                    model = WhisperModel(
                        model_name,
                        device=dev,
                        compute_type=ctype,
                        cpu_threads=8 if dev == "cpu" else 0,
                        local_files_only=local_only,
                    )
                    list(model.transcribe(warmup_audio, beam_size=1, vad_filter=False)[0])
                    self._model = model
                    self.device = dev
                    self.compute_type = ctype
                    break
                except Exception as exc:
                    last_exc = exc
                    logger.warning(
                        "Faster-Whisper init failed on %s (%s, local_only=%s): %s",
                        dev,
                        ctype,
                        local_only,
                        exc,
                    )
            else:
                continue
            break
        else:
            raise RuntimeError(f"Failed to initialize Faster-Whisper: {last_exc}")

        self.model_name = model_name
        self.sample_rate = sample_rate
        logger.info(
            "Loaded Faster-Whisper '%s' on %s (%s)",
            model_name,
            self.device,
            self.compute_type,
        )

    def _transcribe_sync(self, pcm_bytes: bytes) -> tuple[str, float]:
        t0 = time.perf_counter()
        audio_f32 = (
            np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
        )
        segments, _ = self._model.transcribe(
            audio_f32,
            language="en",
            beam_size=1,
            best_of=1,
            temperature=0.0,
            initial_prompt="Real-time voice conversation about objects visible on webcam.",
            condition_on_previous_text=False,
            vad_filter=False,
        )
        text = " ".join(seg.text.strip() for seg in segments).strip()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return text, elapsed_ms

    async def transcribe_pcm16(self, pcm_bytes: bytes) -> tuple[str, float]:
        if not pcm_bytes:
            return "", 0.0
        return await asyncio.to_thread(self._transcribe_sync, pcm_bytes)


def build_asr_provider(
    provider_name: str,
    model_name: str = "base.en",
    device: str = "auto",
    sample_rate: int = 16000,
) -> tuple[ASRProvider | None, str]:
    """Instantiate Faster-Whisper ASR if configured and installed."""
    choice = provider_name.strip().lower()
    if choice in ("none", "off", "disabled"):
        return None, "disabled"

    try:
        asr = FasterWhisperASR(
            model_name=model_name, device=device, sample_rate=sample_rate
        )
        return asr, f"faster_whisper:{model_name}@{asr.device}"
    except ImportError:
        if choice == "faster_whisper":
            logger.warning(
                "ASR_PROVIDER=faster_whisper requested but faster-whisper is not installed"
            )
        else:
            logger.info("faster-whisper not installed; skipping local ASR")
        return None, "not_installed"
    except Exception as exc:
        logger.warning("Failed to initialize Faster-Whisper (%s); ASR disabled", exc)
        return None, "error"
