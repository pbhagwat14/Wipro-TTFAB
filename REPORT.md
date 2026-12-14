# Real-Time Multimodal Voice Agent — Technical Report

## 1. Objective & Architecture
Turn-based vision-voice systems execute **ASR → VLM → TTS** sequentially (`2.5–5.0 s` latency) and transmit redundant video frames. This project implements a decoupled, event-driven streaming pipeline targeting **TTFAB `< 500 ms`** and **barge-in cancellation `< 150 ms`**:

- **Ingestion & Playback**: Full-duplex WebSockets (`0x01` 16 kHz mono PCM16 audio via `AudioWorklet` with AEC; `0x02` 5 FPS JPEG frames; `0x01 + turn_id` 22.05 kHz PCM16 audio output).
- **Concurrency**: `VoiceAgentSession` (`app/pipeline.py`) overlaps **VLM token streaming** (`_vlm_producer`) and **TTS synthesis** (`_tts_consumer`) over an `asyncio.Queue`, aborting immediately on `asyncio.Event` cancellation.

---

## 2. Phase-by-Phase Design

### Phase 1 — Streaming Ingestion & VAD (`app/vad.py`, `static/pcm-processor.js`)
- Single-threaded **Silero VAD ONNX** processes `32 ms` (`512`-sample) frames with `< 1 ms` CPU latency, using a `220 ms` pre-roll ring buffer and `240 ms` endpointing hangover.

### Phase 2 — Dynamic Visual Buffering (`app/visual_buffer.py`)
- Each frame is downscaled to `64×64` BGR (`~1.9–4.2 ms/frame`) and scored via **color-aware BGR MAD** + **64-bit dHash Hamming distance**.
- Frames are retained only on visual change (`>= 0.06`), active speech motion (`>= 0.03` after `0.8 s`), or a `3.0 s` heartbeat. Up to `4` recent keyframes (`<= 512 px`) are sent per turn.

### Phase 3 — Pipelined Inference (`app/asr.py`, `app/vlm.py`, `app/tts.py`)
- **ASR**: In-memory **Faster-Whisper** (`tiny.en`/`small.en`, CUDA `float16` with `int8` CPU fallback, `local_files_only=True` cache priority).
- **VLM**: Pluggable streaming interface supporting local **vLLM** (`Qwen/Qwen2.5-VL-3B-Instruct`), **Gemini** (`gemini-3.5-flash-lite`), and **Mock** modes, keeping up to `8` compact text/audio turns in memory.
- **Early TTS**: `ClauseChunker` flushes the first `2–4` words into bounded-thread **Piper ONNX** (`en_US-lessac-medium`), streaming `40 ms` PCM chunks while generation continues.

### Phase 4 — Barge-In `< 150 ms` (`app/pipeline.py`, `static/app.js`)
- Server tracks remaining scheduled audio duration (`_playback_until_monotonic`) so `agent_speaking` remains active throughout browser playback.
- Speech onset (`96 ms` / 3 voiced frames) triggers `cancel_active_turn()`, stopping VLM/TTS tasks and flushing scheduled WebAudio `AudioBufferSourceNode`s immediately.

---

## 3. Benchmark Results

All benchmarks were captured via [scripts/simulate.py](scripts/simulate.py) using real **Silero VAD ONNX**, **OpenCV frame filtering**, and **Piper ONNX TTS**.

### Backend Comparison
| Configuration | Mean TTFAB | Warm TTFAB | Barge-In | Frames Filtered | Tokens Saved |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **NVIDIA L40S (`Qwen2.5-VL-3B` + CUDA Whisper)** | **384.18 ms** | **238.87–393.49 ms** | **0.71 ms** | **93.3%** (`70/75`) | **16,770** |
| **Mock VLM (Local Pipeline Overhead)** | **268.99 ms** | `173.34–361.39 ms` | **23.46 ms** | **93.3%** (`56/60`) | **13,932** |
| **Cloud Gemini (`3.5-flash-lite`, audio upload)** | `9,011.45 ms` | `7,953.89–9,540.59 ms` | **1.00 ms** | **93.3%** (`42/45`) | **10,320** |

### Per-Turn Breakdown on NVIDIA L40S (`benchmarks/l40s_71284.json`)
| Turn | Scene / Task | Keyframes | ASR | VLM TTFT | Clause | TTS 1st | Total TTFAB | Outcome |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **1** | Red cube identification (cold) | 1 | `28.0 ms` | `446.0 ms` | `58.0 ms` | `80.7 ms` | `612.71 ms` | Accurate |
| **2** | Cube → Blue cup change (multi-turn) | 2 | `21.3 ms` | `72.7 ms` | `125.2 ms` | `124.1 ms` | **`343.25 ms`** | Accurate |
| **3** | Green box description | 2 | `27.2 ms` | `68.7 ms` | `96.1 ms` | `140.6 ms` | **`332.57 ms`** | Accurate |
| **4** | Cross-turn comparison check | 2 | `35.7 ms` | `42.7 ms` | `134.8 ms` | `180.3 ms` | **`393.49 ms`** | Accurate |
| **5** | Yellow star narrative | 2 | `24.8 ms` | `71.4 ms` | `66.8 ms` | `75.9 ms` | **`238.87 ms`** | Accurate |

*(Note: `VLM TTFT = vad_to_vlm_first_token_ms - asr_ms`. Automated unit & WebSocket integration suite `tests/test_pipeline.py` passes **6 / 6** tests.)*

---

## 4. Key Optimizations & Findings
1. **ONNX Thread Bounding (`6–10×` TTS Speedup)**: On the 64-core Xeon host, default ONNX Runtime thread spawning caused `627–1384 ms` Piper TTS stalls; pinning `intra_op_num_threads=2` and warming up at startup reduced first-chunk synthesis to `76–180 ms`.
2. **CUDA ASR + Early Clause Flushing**: Moving Whisper `tiny.en` to CUDA `float16` (`21–36 ms`) and flushing the first `2–4` words brought warm-turn TTFAB to `239–393 ms` (`384.18 ms` overall mean).
3. **Cloud vs. Co-Located GPU**: Sending raw `audio/wav` to free-tier `gemini-3.5-flash-lite` incurred `7.8–9.4 s` remote latency, demonstrating why co-located GPU inference (or local ASR) is essential for sub-500ms voice agents.
