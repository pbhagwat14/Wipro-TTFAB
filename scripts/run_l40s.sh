#!/usr/bin/env bash
set -euo pipefail

# Launcher for an NVIDIA L40S (48 GB VRAM) compute node (e.g. CMInDS Kalpana `anandi`).
# On your laptop, tunnel port 8000 through the login gateway:
#   ssh -L 8000:<compute-node>:8000 <ldapuser>@kalpana.minds.iitb.ac.in
# Then open http://127.0.0.1:8000 in Chrome/Edge.

MODEL="${OPENAI_MODEL:-Qwen/Qwen2.5-VL-3B-Instruct}"
VLLM_PORT="${VLLM_PORT:-8001}"
APP_HOST="${APP_HOST:-0.0.0.0}"
APP_PORT="${APP_PORT:-8000}"
NODE_NAME="$(hostname -s || hostname)"

echo "==> Running on node: ${NODE_NAME}"
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader

if ! curl -sf "http://127.0.0.1:${VLLM_PORT}/health" >/dev/null 2>&1; then
  echo "==> Starting vLLM server (${MODEL}) on 127.0.0.1:${VLLM_PORT}..."
  python -m vllm.entrypoints.openai.api_server \
    --model "${MODEL}" \
    --host 127.0.0.1 \
    --port "${VLLM_PORT}" \
    --dtype bfloat16 \
    --max-model-len 4096 \
    --gpu-memory-utilization 0.65 \
    --limit-mm-per-prompt '{"image":4}' \
    > vllm.log 2>&1 &
  VLLM_PID=$!
  trap 'echo "Stopping vLLM (${VLLM_PID})..."; kill ${VLLM_PID} 2>/dev/null || true' EXIT

  echo "==> Waiting for vLLM to load weights..."
  for i in $(seq 1 180); do
    if curl -sf "http://127.0.0.1:${VLLM_PORT}/health" >/dev/null 2>&1; then
      echo "==> vLLM is ready!"
      break
    fi
    sleep 2
  done
else
  echo "==> Reusing existing vLLM server on 127.0.0.1:${VLLM_PORT}"
fi

export VLM_PROVIDER=openai_compat
export OPENAI_BASE_URL="http://127.0.0.1:${VLLM_PORT}/v1"
export OPENAI_MODEL="${MODEL}"
export ASR_PROVIDER=faster_whisper
export ASR_MODEL="${ASR_MODEL:-small.en}"
export ASR_DEVICE="${ASR_DEVICE:-auto}"
export OMP_NUM_THREADS=2

NVIDIA_LIBS=$(python -c "import glob, site; print(':'.join(glob.glob(site.getsitepackages()[0] + '/nvidia/*/lib')))" 2>/dev/null || true)
if [ -n "${NVIDIA_LIBS}" ]; then
  export LD_LIBRARY_PATH="${NVIDIA_LIBS}:${LD_LIBRARY_PATH:-}"
fi

echo "=================================================================="
echo "Tunnel from your laptop:"
echo "  ssh -L ${APP_PORT}:${NODE_NAME}:${APP_PORT} <ldapuser>@kalpana.minds.iitb.ac.in"
echo "Then open: http://127.0.0.1:${APP_PORT}"
echo "=================================================================="

python -m uvicorn app.server:app --host "${APP_HOST}" --port "${APP_PORT}"
