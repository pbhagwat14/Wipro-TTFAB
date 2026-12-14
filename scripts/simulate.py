"""Reproducible simulation & latency benchmark for the multimodal voice agent."""
from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import struct
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import websockets

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.config import settings
from app.pipeline import BIN_AUDIO_IN, BIN_AUDIO_OUT, BIN_VIDEO_IN


def make_scene_jpeg(frame_idx: int, label: str, color_bgr: tuple[int, int, int]) -> bytes:
    """Create a 640x480 synthetic webcam frame; static background with an object overlay."""
    img = np.full((480, 640, 3), (32, 38, 48), dtype=np.uint8)
    # Subtle sensor noise (like a real webcam) to verify visual filter ignores static noise
    rng = np.random.default_rng(seed=frame_idx)
    noise = rng.integers(-2, 3, size=img.shape, dtype=np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    if label:
        cv2.rectangle(img, (210, 120), (430, 340), color_bgr, -1)
        cv2.putText(
            img,
            label,
            (225, 240),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
    ok, enc = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
    assert ok
    return enc.tobytes()


_SIM_PIPER_VOICE = None


def _get_sim_piper_voice():
    global _SIM_PIPER_VOICE
    if _SIM_PIPER_VOICE is not None:
        return _SIM_PIPER_VOICE
    onnx_path = ROOT / settings.models_dir / f"{settings.piper_voice}.onnx"
    if not onnx_path.exists():
        return None
    from app.tts import PiperTTSProvider

    _SIM_PIPER_VOICE = PiperTTSProvider(onnx_path)._voice
    return _SIM_PIPER_VOICE


def synthesize_query_pcm16(text: str, target_sr: int = 16000) -> bytes:
    """Generate realistic 16kHz speech PCM16 using local Piper if available, else modulated tone."""
    voice = _get_sim_piper_voice()
    if voice is not None:
        pcm_parts: list[bytes] = []
        src_sr = int(voice.config.sample_rate)
        for chunk in voice.synthesize(text):
            if chunk.audio_int16_bytes:
                pcm_parts.append(chunk.audio_int16_bytes)
        raw = np.frombuffer(b"".join(pcm_parts), dtype=np.int16).astype(np.float32)
        if src_sr != target_sr and len(raw) > 0:
            n_out = int(round(len(raw) * target_sr / src_sr))
            x_old = np.linspace(0, 1, len(raw), endpoint=False)
            x_new = np.linspace(0, 1, n_out, endpoint=False)
            raw = np.interp(x_new, x_old, raw)
        return np.clip(raw, -32768, 32767).astype(np.int16).tobytes()

    # Fallback: 1.0s voiced formant-like signal
    t = np.arange(target_sr, dtype=np.float32) / target_sr
    env = 0.5 * (1.0 - np.cos(2 * np.pi * t * 3.0))
    sig = env * (0.25 * np.sin(2 * np.pi * 180 * t) + 0.15 * np.sin(2 * np.pi * 420 * t))
    return (sig * 32767.0).astype(np.int16).tobytes()


async def stream_pcm_realtime(ws, pcm_bytes: bytes, trailing_silence_ms: int = 400) -> None:
    """Stream PCM16 in 32ms chunks (512 samples = 1024 bytes) at real-time pace."""
    chunk_bytes = 1024
    for i in range(0, len(pcm_bytes), chunk_bytes):
        chunk = pcm_bytes[i : i + chunk_bytes]
        if len(chunk) < chunk_bytes:
            chunk = chunk + b"\x00" * (chunk_bytes - len(chunk))
        await ws.send(bytes([BIN_AUDIO_IN]) + chunk)
        await asyncio.sleep(0.032)

    silence = b"\x00" * chunk_bytes
    for _ in range(max(1, trailing_silence_ms // 32)):
        await ws.send(bytes([BIN_AUDIO_IN]) + silence)
        await asyncio.sleep(0.032)


async def run_simulation(ws_url: str, mode: str, turns: int, out_path: Path) -> dict:
    url = f"{ws_url}?mode={mode}" if mode else ws_url
    scenes = [
        ("RED CUBE", (40, 40, 220), "What object and color am I holding up right now?"),
        ("BLUE CUP", (220, 90, 30), "What changed in my hand compared to before?"),
        ("GREEN BOX", (50, 190, 60), "Describe the object you see now in one short sentence."),
        ("GREEN BOX", (50, 190, 60), "Is it the same object as the previous turn?"),
        ("YELLOW STAR", (30, 200, 230), "Tell me a detailed story about this yellow object and space travel."),
    ]

    queries = [synthesize_query_pcm16(scenes[i % len(scenes)][2]) for i in range(turns)]
    barge_in_pcm = synthesize_query_pcm16("Stop! Just tell me what color it is.")

    results: list[dict] = []
    barge_in_results: list[dict] = []
    latest_visual_stats: dict = {}

    async with websockets.connect(url, max_size=8 * 1024 * 1024) as ws:
        ready = json.loads(await ws.recv())
        print(f"Connected: {ready}")

        turn_done = asyncio.Event()
        first_audio_received = asyncio.Event()
        current_turn_data: dict = {}
        barge_in_seen = asyncio.Event()

        async def receiver() -> None:
            nonlocal latest_visual_stats
            async for msg in ws:
                if isinstance(msg, bytes):
                    if msg[0] == BIN_AUDIO_OUT:
                        turn_id = struct.unpack(">I", msg[1:5])[0]
                        if "client_first_audio_ns" not in current_turn_data:
                            current_turn_data["client_first_audio_ns"] = time.perf_counter_ns()
                            current_turn_data["audio_turn_id"] = turn_id
                            first_audio_received.set()
                else:
                    data = json.loads(msg)
                    mtype = data.get("type")
                    if mtype == "visual_stats":
                        latest_visual_stats = data
                    elif mtype == "barge_in":
                        barge_in_results.append(data)
                        barge_in_seen.set()
                    elif mtype == "turn_end":
                        current_turn_data["turn_end"] = data
                        latest_visual_stats = data.get("visual_stats", latest_visual_stats)
                        turn_done.set()

        recv_task = asyncio.create_task(receiver())

        try:
            for idx in range(turns):
                label, color, prompt_text = scenes[idx % len(scenes)]
                turn_done.clear()
                first_audio_received.clear()
                current_turn_data = {}

                # Stream 15 frames (~3s at 5 FPS) where background is mostly static
                for f_i in range(15):
                    jpeg = make_scene_jpeg(f_i, label, color)
                    await ws.send(bytes([BIN_VIDEO_IN]) + jpeg)
                    await asyncio.sleep(0.05)

                print(f"\n[Turn {idx + 1}/{turns}] Query: {prompt_text}")
                await stream_pcm_realtime(ws, queries[idx], trailing_silence_ms=350)
                await asyncio.wait_for(turn_done.wait(), timeout=20.0)
                t_end = current_turn_data["turn_end"]
                results.append(t_end)
                print(
                    f"  TTFAB: {t_end.get('ttfab_ms')} ms | "
                    f"VLM TTFT: {t_end.get('vad_to_vlm_first_token_ms')} ms | "
                    f"TTS 1st: {t_end.get('clause_to_tts_first_byte_ms')} ms | "
                    f"Keyframes: {t_end.get('keyframes_used')} | "
                    f"Text: {t_end.get('assistant_text')}"
                )

            # Phase 4 Barge-In Test: start a long answer, wait for first audio, then interrupt!
            print("\n[Barge-In Test] Starting long response and interrupting mid-stream...")
            turn_done.clear()
            first_audio_received.clear()
            barge_in_seen.clear()
            current_turn_data = {}

            long_pcm = synthesize_query_pcm16(
                "Tell me a very long forty sentence story about space exploration and galaxies."
            )
            await stream_pcm_realtime(ws, long_pcm, trailing_silence_ms=350)
            await asyncio.wait_for(first_audio_received.wait(), timeout=15.0)
            await asyncio.sleep(0.01)

            # Interrupt immediately while agent audio is actively streaming!
            await stream_pcm_realtime(ws, barge_in_pcm[: 16000 * 2], trailing_silence_ms=350)
            try:
                await asyncio.wait_for(barge_in_seen.wait(), timeout=10.0)
            except TimeoutError:
                print("  Warning: turn finished before barge-in speech onset arrived")
            await asyncio.wait_for(turn_done.wait(), timeout=15.0)
            print(f"  Barge-In Events: {barge_in_results}")
        finally:
            recv_task.cancel()
            await asyncio.gather(recv_task, return_exceptions=True)

    ttfabs = [r["ttfab_ms"] for r in results if r.get("ttfab_ms") is not None]
    summary = {
        "mode": mode or "default",
        "turns_completed": len(results),
        "ttfab_ms": {
            "values": ttfabs,
            "mean": round(statistics.mean(ttfabs), 2) if ttfabs else None,
            "median": round(statistics.median(ttfabs), 2) if ttfabs else None,
            "min": round(min(ttfabs), 2) if ttfabs else None,
            "max": round(max(ttfabs), 2) if ttfabs else None,
        },
        "barge_in_events": barge_in_results,
        "visual_efficiency": latest_visual_stats,
        "turn_details": results,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved benchmark results to {out_path}")
    return summary


def main() -> None:
    import subprocess
    import urllib.request

    parser = argparse.ArgumentParser(description="Run reproducible voice agent benchmark")
    parser.add_argument("--url", default="ws://127.0.0.1:8000/ws/stream")
    parser.add_argument("--mode", default="", choices=["", "gemini", "openai_compat", "mock"])
    parser.add_argument("--turns", type=int, default=4)
    parser.add_argument("--out", type=Path, default=ROOT / "benchmarks" / "latest_results.json")
    parser.add_argument(
        "--start-server",
        action="store_true",
        help="Start local uvicorn server for the duration of the benchmark",
    )
    args = parser.parse_args()

    proc = None
    if args.start_server:
        proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "app.server:app",
                "--host",
                "127.0.0.1",
                "--port",
                "8000",
                "--log-level",
                "info",
            ],
            cwd=str(ROOT),
        )
        ready = False
        for _ in range(360):
            if proc.poll() is not None:
                raise RuntimeError(f"uvicorn exited early with code {proc.returncode}")
            try:
                with urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=1) as resp:
                    if resp.status == 200:
                        ready = True
                        break
            except Exception:
                time.sleep(0.25)
        if not ready:
            proc.terminate()
            raise TimeoutError("uvicorn server did not become healthy within 90s")

    try:
        summary = asyncio.run(run_simulation(args.url, args.mode, args.turns, args.out))
        print(json.dumps({k: v for k, v in summary.items() if k != "turn_details"}, indent=2))
    finally:
        if proc is not None:
            proc.terminate()
            proc.wait(timeout=5)


if __name__ == "__main__":
    main()
