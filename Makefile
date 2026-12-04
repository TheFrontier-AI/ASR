# ASR — Whisper speech-to-text web UI
PY ?= python3
VENV ?= .venv
PORT ?= 8200

.PHONY: venv install install-mlx install-whisper dev test serve vllm vllm-stop bench lint clean

venv:
	$(PY) -m venv $(VENV)

install: venv            ## web UI + vLLM client (any machine)
	$(VENV)/bin/pip install -e ".[dev]"

install-mlx: venv        ## Mac with Apple Silicon: run Whisper locally with MLX
	$(VENV)/bin/pip install -e ".[dev,mlx]"

install-whisper: venv    ## CPU / CUDA fallback with openai-whisper
	$(VENV)/bin/pip install -e ".[dev,whisper]"

test:
	$(VENV)/bin/python -m pytest -q

serve:                   ## start the web UI (reads .env)
	$(VENV)/bin/asr serve --port $(PORT)

dev:                     ## web UI with auto-reload and no model (fake backend)
	ASR_BACKEND=fake $(VENV)/bin/asr serve --port $(PORT) --reload

vllm:                    ## start the vLLM Whisper server in Docker on a NVIDIA GPU box
	bash deploy/run_vllm.sh

vllm-stop:
	docker rm -f asr-vllm

bench:                   ## load test vLLM at 1..64 concurrent requests: make bench FILE=talk.wav
	$(VENV)/bin/asr bench --url http://127.0.0.1:8100/v1 --file $(FILE) -c 1 8 16 32 64

clean:
	rm -rf $(VENV) data .pytest_cache build dist *.egg-info
