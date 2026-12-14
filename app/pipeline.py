from __future__ import annotations

import asyncio
import contextlib
import logging
import struct
import time
from collections.abc import Awaitable, Callable
from dataclasses import asdict, dataclass

from app.asr import ASRProvider
from app.tts import ClauseChunker, TTSProvider
from app.vad import StreamingVAD, pcm16_to_wav_bytes
from app.visual_buffer import DynamicVisualBuffer
from app.vlm import TurnRecord, VLMProvider

logger = logging.getLogger(__name__)

# Binary WebSocket frame prefixes
BIN_AUDIO_OUT = 0x01
BIN_AUDIO_IN = 0x01
BIN_VIDEO_IN = 0x02


@dataclass(slots=True)
class TurnMetrics:
    """High-resolution per-turn latency & visual efficiency metrics."""

    turn_id: int
    speech_duration_ms: float
    keyframes_used: int
    asr_ms: float | None = None
    vad_to_vlm_first_token_ms: float | None = None
    vlm_first_token_to_clause_ms: float | None = None
    clause_to_tts_first_byte_ms: float | None = None
    ttfab_ms: float | None = None
    total_turn_ms: float | None = None
    interrupted: bool = False
    barge_in_cancel_ms: float | None = None
    user_text: str = ""
    assistant_text: str = ""

    def to_dict(self) -> dict:
        d = asdict(self)
        for key in (
            "speech_duration_ms",
            "asr_ms",
            "vad_to_vlm_first_token_ms",
            "vlm_first_token_to_clause_ms",
            "clause_to_tts_first_byte_ms",
            "ttfab_ms",
            "total_turn_ms",
            "barge_in_cancel_ms",
        ):
            if d[key] is not None:
                d[key] = round(d[key], 2)
        return d


class VoiceAgentSession:
    """Event-driven async coordinator decoupling ingestion, visual buffering, VLM, and TTS."""

    def __init__(
        self,
        vad: StreamingVAD,
        visual_buffer: DynamicVisualBuffer,
        vlm: VLMProvider,
        tts: TTSProvider,
        send_json: Callable[[dict], Awaitable[None]],
        send_bytes: Callable[[bytes], Awaitable[None]],
        asr: ASRProvider | None = None,
        use_asr_for_all_vlms: bool = False,
        sample_rate: int = 16000,
        max_history_turns: int = 8,
        first_chunk_min_words: int = 4,
        first_chunk_max_words: int = 8,
    ) -> None:
        self.vad = vad
        self.visual_buffer = visual_buffer
        self.vlm = vlm
        self.tts = tts
        self.asr = asr
        self.use_asr_for_all_vlms = use_asr_for_all_vlms
        self.send_json = send_json
        self.send_bytes = send_bytes
        self.sample_rate = sample_rate
        self.max_history_turns = max_history_turns
        self.first_chunk_min_words = first_chunk_min_words
        self.first_chunk_max_words = first_chunk_max_words

        self.history: list[TurnRecord] = []
        self.turn_metrics: list[TurnMetrics] = []
        self._turn_counter = 0

        self._active_turn_task: asyncio.Task | None = None
        self._active_cancel_event: asyncio.Event | None = None
        self._active_metrics: TurnMetrics | None = None
        self._agent_speaking = False
        self._playback_until_monotonic = 0.0
        self._closed = False

    @property
    def agent_speaking(self) -> bool:
        return self._agent_speaking or (time.monotonic() < self._playback_until_monotonic)

    async def handle_video_frame(self, jpeg_bytes: bytes) -> None:
        """Ingest a webcam JPEG frame through Phase 2 dynamic visual filtering."""
        kept, score, reason = self.visual_buffer.ingest_jpeg(
            jpeg_bytes, user_speaking=self.vad.is_speaking
        )
        # Emit periodic/kept frame updates so UI displays real-time token savings
        if kept or (self.visual_buffer.stats.frames_received % 5 == 0):
            await self.send_json(
                {
                    "type": "visual_stats",
                    "kept": kept,
                    "change_score": round(score, 4),
                    "reason": reason,
                    **self.visual_buffer.stats.to_dict(),
                }
            )

    async def handle_audio_chunk(self, pcm_bytes: bytes) -> None:
        """Ingest 16kHz PCM16 mic bytes through Phase 1 VAD & Phase 4 barge-in."""
        events = self.vad.process_pcm16(pcm_bytes, agent_is_speaking=self.agent_speaking)
        for ev in events:
            if ev.kind == "speech_start":
                await self.send_json({"type": "vad_state", "state": "speaking", "prob": round(ev.prob, 3)})
            elif ev.kind == "barge_in":
                cancel_ms = await self.cancel_active_turn(ev.timestamp_ns)
                await self.send_json(
                    {
                        "type": "barge_in",
                        "turn_id": self._turn_counter,
                        "cancel_latency_ms": round(cancel_ms, 2),
                    }
                )
            elif ev.kind == "speech_end":
                await self.send_json(
                    {
                        "type": "vad_state",
                        "state": "processing",
                        "speech_duration_ms": round(ev.duration_ms, 1),
                    }
                )
                await self.start_turn(
                    pcm_bytes=ev.pcm_bytes,
                    speech_duration_ms=ev.duration_ms,
                    t_speech_end_ns=ev.timestamp_ns,
                )

    async def handle_text_prompt(self, text: str) -> None:
        """Allow explicit text turn (useful for testing/accessibility alongside webcam)."""
        if self.agent_speaking:
            await self.cancel_active_turn(time.perf_counter_ns())
        await self.start_turn(
            pcm_bytes=b"",
            speech_duration_ms=0.0,
            t_speech_end_ns=time.perf_counter_ns(),
            prompt_override=text,
        )

    async def start_turn(
        self,
        pcm_bytes: bytes,
        speech_duration_ms: float,
        t_speech_end_ns: int,
        prompt_override: str | None = None,
    ) -> None:
        """Cancel any stale turn and launch a new pipelined VLM+TTS turn."""
        if self._active_turn_task and not self._active_turn_task.done():
            await self.cancel_active_turn(time.perf_counter_ns())

        self._turn_counter += 1
        turn_id = self._turn_counter
        cancel_event = asyncio.Event()
        self._active_cancel_event = cancel_event
        self._active_turn_task = asyncio.create_task(
            self._run_turn(
                turn_id=turn_id,
                pcm_bytes=pcm_bytes,
                speech_duration_ms=speech_duration_ms,
                t_speech_end_ns=t_speech_end_ns,
                cancel_event=cancel_event,
                prompt_override=prompt_override,
            )
        )

    async def cancel_active_turn(self, t_trigger_ns: int) -> float:
        """Immediately abort active VLM generation & TTS synthesis on user barge-in."""
        if self._active_cancel_event is not None:
            self._active_cancel_event.set()
        self._agent_speaking = False
        self._playback_until_monotonic = 0.0

        task = self._active_turn_task
        if task and not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await asyncio.wait_for(task, timeout=0.08)

        cancel_ms = (time.perf_counter_ns() - t_trigger_ns) / 1e6
        if self._active_metrics is not None:
            self._active_metrics.interrupted = True
            self._active_metrics.barge_in_cancel_ms = cancel_ms
        return cancel_ms

    async def _run_turn(
        self,
        turn_id: int,
        pcm_bytes: bytes,
        speech_duration_ms: float,
        t_speech_end_ns: int,
        cancel_event: asyncio.Event,
        prompt_override: str | None = None,
    ) -> None:
        keyframes = self.visual_buffer.get_keyframes_for_turn()
        metrics = TurnMetrics(
            turn_id=turn_id,
            speech_duration_ms=speech_duration_ms,
            keyframes_used=len(keyframes),
        )
        self._active_metrics = metrics
        self._agent_speaking = True

        effective_prompt = prompt_override
        if (
            effective_prompt is None
            and pcm_bytes
            and self.asr is not None
            and (getattr(self.vlm, "requires_text_asr", False) or self.use_asr_for_all_vlms)
        ):
            transcript, asr_ms = await self.asr.transcribe_pcm16(pcm_bytes)
            metrics.asr_ms = asr_ms
            if cancel_event.is_set():
                self._agent_speaking = False
                return
            if not transcript:
                self._agent_speaking = False
                await self.send_json({"type": "vad_state", "state": "listening"})
                return
            effective_prompt = transcript
            metrics.user_text = transcript
            await self.send_json(
                {
                    "type": "user_transcript",
                    "turn_id": turn_id,
                    "text": transcript,
                    "asr_ms": round(asr_ms, 2),
                }
            )
        elif effective_prompt:
            metrics.user_text = effective_prompt

        clause_queue: asyncio.Queue[str | None] = asyncio.Queue()
        chunker = ClauseChunker(
            first_min_words=self.first_chunk_min_words,
            first_max_words=self.first_chunk_max_words,
        )
        full_response_parts: list[str] = []

        t_vlm_first_token_ns: int | None = None
        t_first_clause_ns: int | None = None
        t_tts_first_byte_ns: int | None = None

        await self.send_json(
            {
                "type": "turn_start",
                "turn_id": turn_id,
                "keyframes_used": len(keyframes),
                "tts_sample_rate": self.tts.sample_rate,
            }
        )

        async def _vlm_producer() -> None:
            nonlocal t_vlm_first_token_ns, t_first_clause_ns
            try:
                async for delta in self.vlm.stream_response(
                    pcm_bytes=pcm_bytes,
                    keyframes_jpeg=keyframes,
                    history=self.history[-self.max_history_turns :],
                    cancel_event=cancel_event,
                    prompt_override=effective_prompt,
                ):
                    if cancel_event.is_set():
                        break
                    now_ns = time.perf_counter_ns()
                    if t_vlm_first_token_ns is None:
                        t_vlm_first_token_ns = now_ns
                        metrics.vad_to_vlm_first_token_ms = (
                            t_vlm_first_token_ns - t_speech_end_ns
                        ) / 1e6

                    full_response_parts.append(delta)
                    await self.send_json(
                        {"type": "assistant_delta", "turn_id": turn_id, "text": delta}
                    )

                    for clause in chunker.push(delta):
                        if t_first_clause_ns is None:
                            t_first_clause_ns = time.perf_counter_ns()
                            if t_vlm_first_token_ns is not None:
                                metrics.vlm_first_token_to_clause_ms = (
                                    t_first_clause_ns - t_vlm_first_token_ns
                                ) / 1e6
                        await clause_queue.put(clause)

                if not cancel_event.is_set():
                    tail = chunker.flush()
                    if tail:
                        if t_first_clause_ns is None:
                            t_first_clause_ns = time.perf_counter_ns()
                            if t_vlm_first_token_ns is not None:
                                metrics.vlm_first_token_to_clause_ms = (
                                    t_first_clause_ns - t_vlm_first_token_ns
                                ) / 1e6
                        await clause_queue.put(tail)
            finally:
                await clause_queue.put(None)

        async def _tts_consumer() -> None:
            nonlocal t_tts_first_byte_ns
            header = struct.pack(">BI", BIN_AUDIO_OUT, turn_id)
            while True:
                clause = await clause_queue.get()
                if clause is None or cancel_event.is_set():
                    break
                async for audio_chunk in self.tts.synthesize_stream(clause, cancel_event):
                    if cancel_event.is_set():
                        break
                    if t_tts_first_byte_ns is None:
                        t_tts_first_byte_ns = time.perf_counter_ns()
                        metrics.ttfab_ms = (t_tts_first_byte_ns - t_speech_end_ns) / 1e6
                        if t_first_clause_ns is not None:
                            metrics.clause_to_tts_first_byte_ms = (
                                t_tts_first_byte_ns - t_first_clause_ns
                            ) / 1e6
                        await self.send_json(
                            {
                                "type": "ttfab",
                                "turn_id": turn_id,
                                "ttfab_ms": round(metrics.ttfab_ms, 2),
                            }
                        )
                    chunk_sec = len(audio_chunk) / (2.0 * self.tts.sample_rate)
                    self._playback_until_monotonic = (
                        max(time.monotonic(), self._playback_until_monotonic) + chunk_sec
                    )
                    await self.send_bytes(header + audio_chunk)

        vlm_task = asyncio.create_task(_vlm_producer())
        tts_task = asyncio.create_task(_tts_consumer())

        try:
            await asyncio.gather(vlm_task, tts_task)
        except asyncio.CancelledError:
            cancel_event.set()
            vlm_task.cancel()
            tts_task.cancel()
            await asyncio.gather(vlm_task, tts_task, return_exceptions=True)
            raise
        except Exception as exc:
            logger.exception("Error in turn %d: %s", turn_id, exc)
            await self.send_json({"type": "error", "turn_id": turn_id, "message": str(exc)})
        finally:
            self._agent_speaking = False
            metrics.total_turn_ms = (time.perf_counter_ns() - t_speech_end_ns) / 1e6
            assistant_text = "".join(full_response_parts).strip()
            if metrics.interrupted and assistant_text:
                assistant_text = f"{assistant_text} [interrupted]"
            metrics.assistant_text = assistant_text

            if assistant_text:
                user_wav = (
                    pcm16_to_wav_bytes(pcm_bytes, sample_rate=self.sample_rate)
                    if pcm_bytes and not effective_prompt
                    else None
                )
                self.history.append(
                    TurnRecord(
                        user_wav_bytes=user_wav,
                        user_text=effective_prompt,
                        assistant_text=assistant_text,
                    )
                )
                if len(self.history) > self.max_history_turns:
                    self.history = self.history[-self.max_history_turns :]

            self.turn_metrics.append(metrics)
            if not self._closed:
                with contextlib.suppress(Exception):
                    await self.send_json(
                        {
                            "type": "turn_end",
                            **metrics.to_dict(),
                            "visual_stats": self.visual_buffer.stats.to_dict(),
                        }
                    )

    async def close(self) -> None:
        self._closed = True
        if self._active_turn_task and not self._active_turn_task.done():
            await self.cancel_active_turn(time.perf_counter_ns())
