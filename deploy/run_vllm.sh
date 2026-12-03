#!/usr/bin/env bash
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
GPU_UTIL="${VLLM_GPU_UTIL:-0.35}"      # fraction of GPU memory reserved; turbo needs ~4 GB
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
  --served-model-name "${MODEL}" --dtype half --gpu-memory-utilization "${GPU_UTIL}" \
  --max-num-seqs 8 --port 8000
echo "vLLM starting on http://0.0.0.0:${PORT}/v1 (model ${MODEL}); follow with: docker logs -f asr-vllm"
echo "Set VLLM_BASE_URL=http://<this-host>:${PORT}/v1 in the web UI's .env"
