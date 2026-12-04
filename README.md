# ASR — Whisper speech-to-text with a web UI

Transcribe many audio/video files at once, or speak straight into the browser, using
**OpenAI Whisper**. The heavy lifting runs on a **vLLM** server (OpenAI-compatible
`/v1/audio/transcriptions`); the web UI, API and CLI run anywhere, including a Mac.

![ASR web UI: Thai transcripts of two uploaded files, served by vLLM with whisper-large-v3-turbo](docs/webui.png)

```
Mac (web UI, :8200)  ──HTTP──▶  vLLM + Whisper on a NVIDIA GPU box (:8100)
         │
         └── or fully on the Mac: mlx-whisper (Apple Silicon) / openai-whisper
```

Features
- Multiple files per upload (mp3, wav, m4a, ogg, webm, mp4, mov, flac, …), parallel jobs with progress
- Microphone recording in the browser (MediaRecorder) → transcribed on stop
- Long audio split **on silence** into ~20 s chunks, merged back with timestamps (previous text is
  carried as the Whisper prompt on the mlx/whisper backends; off for vLLM, where prompts degrade output)
- Language auto-detect or fixed (Thai, English, Japanese, Chinese, …)
- Download **TXT / SRT / VTT / JSON**, copy to clipboard
- Same pipeline from the command line: `asr transcribe *.mp3 -l th -f srt txt -o out/`
- Backends: `vllm` (default), `mlx` (Apple Silicon), `whisper` (CPU/CUDA), `fake` (UI tests, CI)

## 1. Quick start on a Mac (web UI → remote vLLM)

```bash
brew install ffmpeg
git clone https://github.com/TheFrontier-AI/ASR.git && cd ASR
make install                 # python3 -m venv .venv && pip install -e ".[dev]"
cp .env.example .env         # set VLLM_BASE_URL=http://<gpu-box>:8100/v1
make serve                   # http://localhost:8200
```

Microphone access in the browser needs `http://localhost` or HTTPS. To use the mic from other devices,
run `bash deploy/make_cert.sh` once and set `ASR_SSL_CERT`/`ASR_SSL_KEY` in `.env` (self-signed; the
browser shows a warning the first time, accept it and the page becomes a secure context).

### Mac only, no GPU box (Apple Silicon)

```bash
make install-mlx             # adds mlx-whisper
ASR_BACKEND=mlx make serve   # model: mlx-community/whisper-large-v3-turbo (downloaded on first use)
```

`openai-whisper` on CPU also works (`make install-whisper`, `ASR_BACKEND=whisper`) but is slow.
vLLM itself has no Apple GPU support, which is why the Mac talks to a GPU machine for vLLM.

## 2. The Whisper server (vLLM, NVIDIA GPU, Linux)

```bash
bash deploy/run_vllm.sh            # docker, port 8100, openai/whisper-large-v3-turbo
docker logs -f asr-vllm            # wait for "Application startup complete"
curl http://localhost:8100/v1/models
```

Or everything on the GPU box with Docker Compose (vLLM + web UI):

```bash
docker compose up -d               # UI on :8200, vLLM on :8100
```

Model choices (set `VLLM_MODEL` and the script's second argument): `openai/whisper-large-v3-turbo`
(fast, 1.6 GB, no translation), `openai/whisper-large-v3` (best accuracy, 3 GB), `openai/whisper-medium`,
`openai/whisper-small`. Thai works with all of them; large-v3 is the most accurate for Thai.

## 3. Configuration

Everything is an environment variable (a `.env` file next to the code is read automatically):

| Variable | Default | Meaning |
|---|---|---|
| `ASR_BACKEND` | `vllm` | `vllm` / `mlx` / `whisper` / `fake` |
| `VLLM_BASE_URL` | `http://127.0.0.1:8100/v1` | OpenAI-compatible base URL |
| `VLLM_MODEL` | `openai/whisper-large-v3-turbo` | model id served by vLLM |
| `VLLM_API_KEY` | empty | bearer token if the server requires one |
| `VLLM_USE_PROMPT` | `0` | pass previous chunk text as prompt to vLLM (hurts quality on Whisper/vLLM, keep 0) |
| `MLX_MODEL` | `mlx-community/whisper-large-v3-turbo` | MLX model repo |
| `WHISPER_MODEL` | `turbo` | openai-whisper model name |
| `ASR_PORT` / `ASR_HOST` | `8200` / `0.0.0.0` | web UI bind |
| `ASR_WORKERS` | `2` | files transcribed in parallel |
| `ASR_CHUNK_S` | `20` | chunk length in seconds (0 = send whole file) |
| `ASR_MAX_UPLOAD_MB` | `500` | per-file upload limit |
| `ASR_DATA_DIR` | `./data` | uploads |
| `ASR_SSL_CERT` / `ASR_SSL_KEY` | empty | serve HTTPS with this certificate (see `deploy/make_cert.sh`) |

## 4. API

```
GET  /api/health                      backend + model status, languages
POST /api/jobs                        multipart: files (repeatable), language=auto|th|en|…
GET  /api/jobs                        all jobs (status, progress)
GET  /api/jobs/{id}                   job + transcript {text, segments[{start,end,text}], language, duration}
GET  /api/jobs/{id}/download?format=txt|srt|vtt|json
DELETE /api/jobs/{id}
```

Example:

```bash
curl -F files=@talk.mp3 -F files=@meeting.m4a -F language=th http://localhost:8200/api/jobs
curl http://localhost:8200/api/jobs/<id>/download?format=srt -o meeting.srt
```

## 5. CLI

```bash
asr transcribe interview.mp3 -l th -f srt txt json -o out/
asr transcribe clip.wav --backend mlx           # force a backend
asr serve --port 8200                           # same as make serve
```

## 6. Development

```bash
make dev        # UI with the fake backend and auto-reload, no model needed
make test       # pytest: chunker, formats, API
```

Layout: `asr_app/audio.py` (ffmpeg, silence-aware chunking) · `asr_app/backends/` · `asr_app/transcribe.py`
(pipeline) · `asr_app/jobs.py` (queue) · `asr_app/server.py` (FastAPI) · `asr_app/static/index.html` (UI) ·
`asr_app/cli.py` · `deploy/` (vLLM script, systemd unit, launchd plist) · `docker-compose.yml`.

## 7. Notes and limits

- Timestamps come from chunk boundaries (vLLM returns one segment per request); with `ASR_CHUNK_S=20`
  subtitles are at most ~20 s long. The `mlx`/`whisper` backends return Whisper's own finer segments.
- `whisper-large-v3-turbo` cannot translate to English; use `whisper-large-v3` for `/v1/audio/translations`.
- The official vLLM image has no `librosa`/`soundfile`; `deploy/run_vllm.sh` and the compose file install
  them once into a small volume (`asr-vllm-pydeps`) and start vLLM from that venv. Without this every
  upload fails with `Invalid or unsupported audio file`.
- vLLM limits a single upload to `VLLM_MAX_AUDIO_CLIP_FILESIZE_MB` (set to 200 in the deploy script);
  the UI never sends more than one chunk at a time, so this only matters with `ASR_CHUNK_S=0`.
- Jobs live in memory; restart the UI and the list is empty (uploads stay in `ASR_DATA_DIR`).

---

# ภาษาไทย

ระบบถอดเสียงเป็นข้อความด้วย OpenAI Whisper มีหน้าเว็บสำหรับทดสอบ รับได้หลายไฟล์พร้อมกัน
หรืออัดเสียงจากไมค์ในเบราว์เซอร์ได้เลย ตัวโมเดลรันบนเซิร์ฟเวอร์ vLLM (เครื่องที่มี GPU NVIDIA)
ส่วนหน้าเว็บ/CLI รันบน Mac ได้ทันที

![หน้าเว็บ ASR](docs/webui.png)

**ใช้งานบน Mac**
1. `brew install ffmpeg`
2. `git clone https://github.com/TheFrontier-AI/ASR.git && cd ASR && make install`
3. `cp .env.example .env` แล้วแก้ `VLLM_BASE_URL` ให้ชี้ไปที่เครื่อง GPU เช่น `http://100.96.62.48:8100/v1`
4. `make serve` แล้วเปิด http://localhost:8200

**ถ้าอยากรันโมเดลบน Mac เองทั้งหมด (ชิป Apple Silicon)** ใช้ `make install-mlx` แล้ว `ASR_BACKEND=mlx make serve`
(vLLM ไม่รองรับ GPU ของ Apple จึงต้องใช้ mlx-whisper แทน)

**เซิร์ฟเวอร์โมเดล (เครื่อง GPU)** รัน `bash deploy/run_vllm.sh` หนึ่งครั้ง จะได้ API ที่พอร์ต 8100

**หน้าเว็บ** เลือกภาษา (auto/ไทย/อังกฤษ…) ลากไฟล์มาวางได้หลายไฟล์ หรือกดปุ่มอัดเสียง
ผลลัพธ์ดาวน์โหลดเป็น TXT / SRT / VTT / JSON ได้
