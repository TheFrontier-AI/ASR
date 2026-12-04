#!/usr/bin/env bash
# Copyright (c) 2026 The Frontier Company Limited. All rights reserved.
# Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE). Commercial use requires written permission from The Frontier Company Limited.
# Start the Whisper transcription server (vLLM, OpenAI-compatible API) in Docker on a NVIDIA GPU machine.
# Usage: bash deploy/run_vllm.sh [port] [model]
#
# The official vllm/vllm-openai image lacks the audio decoders (librosa, soundfile) that
# /v1/audio/transcriptions needs, so every upload fails with "Invalid or unsupported audio file".
# Instead of building a second 30 GB image we install them once into a small named volume as a
# venv that sees the image's own packages, and start vLLM from that venv.
set -euo pipefail
PORT="${1:-8100}"
MODEL="${2:-openai/whisper-large-v3-turbo}"
IMAGE="${VLLM_IMAGE:-vllm/vllm-openai:v0.27.1-cu129-ubuntu2404}"
# vLLM refuses to start unless this fraction of GPU memory is free at start-up (default 0.92 would
# need ~112 GB free on a DGX Spark). Weights + KV for turbo stay well below 0.15 of 128 GB.
GPU_UTIL="${VLLM_GPU_UTIL:-0.15}"
# Concurrency: how many requests vLLM decodes at once. Requests above this wait in vLLM's queue.
MAX_SEQS="${VLLM_MAX_NUM_SEQS:-64}"
# KV cache sized for MAX_SEQS instead of a fraction of the GPU. Whisper needs at most ~48 MiB per
# request (448 decoder tokens + cross-attention over 30 s of audio; vLLM's own figure for
# whisper-large-v3-turbo). We reserve MAX_SEQS x 48 MiB x 1.25. Set VLLM_KV_CACHE_GB=8 to force a
# size, or VLLM_KV_CACHE_GB=util to fall back to --gpu-memory-utilization.
KV_PER_SEQ_MIB="${VLLM_KV_PER_SEQ_MIB:-48}"
KV_GB="${VLLM_KV_CACHE_GB:-auto}"
if [ "${KV_GB}" = "util" ]; then
  MEM_ARGS=(--gpu-memory-utilization "${GPU_UTIL}")
else
  if [ "${KV_GB}" = "auto" ]; then
    KV_BYTES=$(( MAX_SEQS * KV_PER_SEQ_MIB * 1024 * 1024 * 5 / 4 ))
    [ "${KV_BYTES}" -lt $((1024*1024*1024)) ] && KV_BYTES=$((1024*1024*1024))
  else
    KV_BYTES=$(awk -v g="${KV_GB}" 'BEGIN{printf "%d", g*1024*1024*1024}')
  fi
  MEM_ARGS=(--gpu-memory-utilization "${GPU_UTIL}" --kv-cache-memory "${KV_BYTES}")
fi
DEPS_VOL="${VLLM_DEPS_VOLUME:-asr-vllm-pydeps}"
PYBIN=/opt/pydeps/venv/bin/python

if ! docker run --rm -v "${DEPS_VOL}:/opt/pydeps" --entrypoint bash "${IMAGE}" \
     -c "test -x ${PYBIN} && ${PYBIN} -c 'import librosa, soundfile'" >/dev/null 2>&1; then
  echo "installing librosa/soundfile into volume ${DEPS_VOL} (one time)…"
  docker run --rm -v "${DEPS_VOL}:/opt/pydeps" --entrypoint bash "${IMAGE}" -c \
    "python3 -m venv --system-site-packages /opt/pydeps/venv && ${PYBIN} -m pip install -q --no-cache-dir 'librosa>=0.10' 'soundfile>=0.12'"
fi

docker rm -f asr-vllm >/dev/null 2>&1 || true
docker run -d --name asr-vllm --restart unless-stopped \
  --gpus all --ipc=host -p "${PORT}:8000" \
  -v "${HOME}/.cache/huggingface:/root/.cache/huggingface" \
  -v "${DEPS_VOL}:/opt/pydeps" \
  -e VLLM_MAX_AUDIO_CLIP_FILESIZE_MB=200 \
  --entrypoint "${PYBIN}" "${IMAGE}" -m vllm.entrypoints.cli.main serve "${MODEL}" \
  --served-model-name "${MODEL}" --dtype half "${MEM_ARGS[@]}" \
  --max-num-seqs "${MAX_SEQS}" --port 8000 ${VLLM_EXTRA_ARGS:-}
echo "vLLM starting on http://0.0.0.0:${PORT}/v1 (model ${MODEL}, max ${MAX_SEQS} concurrent, ${MEM_ARGS[*]})"
echo "follow with: docker logs -f asr-vllm   (look for 'Maximum concurrency for 448 tokens per request')"
echo "Set VLLM_BASE_URL=http://<this-host>:${PORT}/v1 in the web UI's .env"
