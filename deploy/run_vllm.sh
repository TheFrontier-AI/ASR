#!/usr/bin/env bash
# Start the Whisper transcription server (vLLM, OpenAI-compatible) in Docker on a NVIDIA GPU machine.
# Usage: bash deploy/run_vllm.sh [port] [model]
set -euo pipefail
PORT="${1:-8100}"
MODEL="${2:-openai/whisper-large-v3-turbo}"
IMAGE="${VLLM_IMAGE:-vllm/vllm-openai:v0.24.0}"
GPU_UTIL="${VLLM_GPU_UTIL:-0.35}"   # fraction of GPU memory to reserve; turbo needs ~4 GB

docker rm -f asr-vllm >/dev/null 2>&1 || true
docker run -d --name asr-vllm --restart unless-stopped \
  --gpus all --ipc=host -p "${PORT}:8000" \
  -v "${HOME}/.cache/huggingface:/root/.cache/huggingface" \
  -e VLLM_MAX_AUDIO_CLIP_FILESIZE_MB=200 \
  "${IMAGE}" \
  --model "${MODEL}" --served-model-name "${MODEL}" \
  --dtype half --gpu-memory-utilization "${GPU_UTIL}" --max-num-seqs 8 --port 8000
echo "vLLM starting on http://0.0.0.0:${PORT}/v1  (model ${MODEL}); follow with: docker logs -f asr-vllm"
echo "Set VLLM_BASE_URL=http://<this-host>:${PORT}/v1 in the web UI's .env"
