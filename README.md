# Real-Time Multimodal Voice Agent

Low-latency, event-driven streaming voice assistant that ingests continuous webcam video and microphone audio over WebSockets, filters redundant frames to save visual tokens, pipelines VLM token streaming with local TTS, and cancels generation + playback on mid-utterance barge-in (`< 150 ms`).

## Measured Highlights (NVIDIA L40S, 5-Turn Benchmark)
- **Mean TTFAB**: **`384.18 ms`** (`238.87 – 393.49 ms` warm turns; target `< 500 ms`)
- **Barge-In Cancellation**: **`0.71 ms`** (target `< 150 ms`)
- **Visual Token Savings**: **`93.3%`** redundant frames filtered (`16,770` tokens saved)

## Architecture
```text
Browser / Simulator
  ├── Mic (16 kHz PCM16, AEC) ──[0x01]──▶ StreamingVAD (Silero ONNX, 32 ms frames)
  └── Webcam (JPEG @ 5 FPS)   ──[0x02]──▶ DynamicVisualBuffer (BGR MAD + dHash)
                                               │
VoiceAgentSession (asyncio) ◀──────────────────┘
  ├── speech_end ──▶ ASR (Faster-Whisper CUDA) + <=4 Keyframes
  │                    └──▶ VLM (vLLM / Gemini / Mock) ──▶ ClauseChunker (2–4 words)
  │                                                          └──▶ Piper ONNX TTS ──▶ WebAudio
  └── barge_in   ──▶ cancel_event + task cancel + AudioBufferSourceNode.stop()
```

## Quick Start

### 1. Install & Download Local ONNX Models (VAD + TTS)
```bash
python -m venv .venv
.\.venv\Scripts\Activate.ps1        # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python scripts/setup_models.py
```

### 2. Configure & Run
```bash
cp .env.example .env                # Optional: add GEMINI_API_KEY or configure local GPU
uvicorn app.server:app --host 127.0.0.1 --port 8000
```
Open `http://127.0.0.1:8000` in Chrome/Edge, select a backend (**Default**, **Local GPU**, **Gemini**, or **Mock Offline**), and click **Start Live Session**.

### Local GPU Deployment (vLLM + Faster-Whisper CUDA)
```bash
pip install -r requirements.txt -r requirements-gpu.txt
bash scripts/run_l40s.sh            # Launches vLLM Qwen2.5-VL-3B-Instruct (:8001) + app (:8000)
```
*(Slurm cluster users can submit `scripts/kalpana_job.sbatch`; forward port via `ssh -L 18000:<node>:8000 <user>@<host>`.)*

### Docker
```bash
docker build -t multimodal-voice-agent .
docker run --rm -p 8000:8000 --env-file .env multimodal-voice-agent
```

## Tests & Benchmarks
```bash
pytest -v tests/test_pipeline.py
python scripts/simulate.py --start-server --mode mock --turns 4 --out benchmarks/mock_results.json
```

## Repository Layout
| Path | Purpose |
| :--- | :--- |
| [app/vad.py](app/vad.py) | Silero VAD ONNX, pre-roll buffer, barge-in onset detection |
| [app/asr.py](app/asr.py) | In-memory Faster-Whisper ASR (CUDA `float16` / CPU `int8` fallback) |
| [app/visual_buffer.py](app/visual_buffer.py) | Color-aware MAD + dHash frame filter & token telemetry |
| [app/vlm.py](app/vlm.py) | Streaming Gemini, OpenAI-compatible (`vLLM`), and Mock VLM providers |
| [app/tts.py](app/tts.py) | Early `ClauseChunker` + bounded-thread Piper ONNX streaming TTS |
| [app/pipeline.py](app/pipeline.py) | Async session coordinator, playback-window tracking, latency profiling |
| [app/server.py](app/server.py) | FastAPI WebSocket endpoint & static UI server |
| [static/](static/index.html) | Browser UI (`AudioWorklet` capture, webcam frames, live metrics) |
| [scripts/simulate.py](scripts/simulate.py) | Reproducible multi-turn & barge-in benchmark suite |
| [tests/test_pipeline.py](tests/test_pipeline.py) | Unit and WebSocket integration tests (`6/6` passing) |
