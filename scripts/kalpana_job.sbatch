#!/bin/bash
#SBATCH --job-name=voice_agent_l40s
#SBATCH --account=cminds_anandi
#SBATCH --partition=cn3_anandi
#SBATCH --qos=anandi
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail

mkdir -p logs benchmarks
if [ -d ".venv" ]; then
  source .venv/bin/activate
fi

# To run the live server (for SSH port-forwarded browser demo):
#   sbatch scripts/kalpana_job.sbatch
# To run the automated benchmark and exit cleanly:
#   RUN_BENCHMARK=1 sbatch scripts/kalpana_job.sbatch

if [ "${RUN_BENCHMARK:-0}" = "1" ]; then
  MODEL="${OPENAI_MODEL:-Qwen/Qwen2.5-VL-3B-Instruct}"
  VLLM_PORT=8001

  python -m vllm.entrypoints.openai.api_server \
    --model "${MODEL}" \
    --host 127.0.0.1 \
    --port "${VLLM_PORT}" \
    --dtype bfloat16 \
    --max-model-len 4096 \
    --gpu-memory-utilization 0.65 \
    --limit-mm-per-prompt '{"image":4}' \
    > "logs/vllm_${SLURM_JOB_ID}.log" 2>&1 &
  VLLM_PID=$!
  trap 'kill ${VLLM_PID} 2>/dev/null || true' EXIT

  for i in $(seq 1 180); do
    if curl -sf "http://127.0.0.1:${VLLM_PORT}/health" >/dev/null 2>&1; then
      break
    fi
    sleep 2
  done

  export VLM_PROVIDER=openai_compat
  export OPENAI_BASE_URL="http://127.0.0.1:${VLLM_PORT}/v1"
  export OPENAI_MODEL="${MODEL}"
  export ASR_PROVIDER=faster_whisper
  export ASR_MODEL="${ASR_MODEL:-tiny.en}"
  export ASR_DEVICE="${ASR_DEVICE:-auto}"
  export OMP_NUM_THREADS=2

  # Expose CUDA libs bundled with torch/nvidia wheels if present
  NVIDIA_LIBS=$(python -c "import glob, site; print(':'.join(glob.glob(site.getsitepackages()[0] + '/nvidia/*/lib')))" 2>/dev/null || true)
  if [ -n "${NVIDIA_LIBS}" ]; then
    export LD_LIBRARY_PATH="${NVIDIA_LIBS}:${LD_LIBRARY_PATH:-}"
  fi

  python -u scripts/simulate.py --start-server --mode openai_compat --turns 5 --out "benchmarks/l40s_${SLURM_JOB_ID}.json"
else
  bash scripts/run_l40s.sh
fi
