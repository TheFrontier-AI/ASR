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
- **ZIP upload**: a zip of recordings becomes one batch (one job per file inside); download every
  transcript of the batch back as one zip with a `_summary.json`
- **Batch command** that works through a whole set (folders, files, zips) until every file is done:
  resumable, retries transient errors, `asr batch recordings/ -o out/`
- **Open API**: JSON job API plus an **OpenAI-compatible** `/v1/audio/transcriptions`, optional API keys,
  CORS; one global concurrency limit (`ASR_CONCURRENCY`) shared by all users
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
| `ASR_WORKERS` | `4` | files worked on at the same time (the rest wait in the queue) |
| `ASR_CONCURRENCY` | `16` | max requests in flight to the backend, all files and users together; chunks of one file go out in parallel (vLLM). `mlx`/`whisper` always use 1 |
| `ASR_RETRIES` | `3` | retries per chunk on connection errors, 429 and 5xx, with exponential backoff |
| `ASR_API_KEYS` | empty | comma-separated keys; when set, `/api/*` (except `/api/health`) and `/v1/*` need one |
| `ASR_CORS_ORIGINS` | `*` | origins allowed to call the API from a browser |
| `ASR_MAX_ZIP_MB` / `ASR_MAX_ZIP_FILES` | `4096` / `5000` | limits per zip upload (uncompressed size, media files) |
| `ASR_KEEP_JOBS` | `5000` | finished jobs kept in memory; the oldest are dropped (with their uploads) beyond this |
| `ASR_CHUNK_S` | `20` | chunk length in seconds (0 = send whole file) |
| `ASR_MAX_UPLOAD_MB` | `500` | per-file upload limit |
| `ASR_DATA_DIR` | `./data` | uploads |
| `ASR_SSL_CERT` / `ASR_SSL_KEY` | empty | serve HTTPS with this certificate (see `deploy/make_cert.sh`) |

## 4. API

Two styles on the same server (port 8200). With `ASR_API_KEYS` set, send `Authorization: Bearer <key>`
(or `X-API-Key: <key>`, or `?key=<key>` for download links). Interactive docs: `http://<host>:8200/docs`.

**Batch jobs** (upload, poll, download; for many files and long recordings)

```
POST   /api/jobs                         multipart: files (audio, video or .zip; repeatable), language=auto|th|en|…, name
                                         -> {"batch": {...}, "jobs": [...]}; every upload is one batch
GET    /api/jobs[?batch=ID]              jobs (status, progress)
GET    /api/jobs/{id}                    job + transcript {text, segments[{start,end,text}], language, duration}
GET    /api/jobs/{id}/download?format=txt|srt|vtt|json
DELETE /api/jobs/{id}
GET    /api/batches                      batches with counts (queued/running/done/error)
GET    /api/batches/{id}                 batch progress, elapsed time, audio seconds, its jobs
GET    /api/batches/{id}/download?formats=txt,srt   ZIP: one file per transcript and format + _summary.json (+ _errors.txt)
DELETE /api/batches/{id}
GET    /api/download?formats=txt         ZIP of every finished job
GET    /api/health                       backend, model, concurrency, requests in flight, queue counts
```

```bash
# a zip of 100 recordings -> one batch
curl -F files=@meetings.zip -F language=th http://localhost:8200/api/jobs        # note batch.id
curl http://localhost:8200/api/batches/<batch-id>                                 # done / total
curl -o transcripts.zip "http://localhost:8200/api/batches/<batch-id>/download?formats=txt,srt"
```

**OpenAI-compatible** (synchronous: the response is the transcript; long files are chunked and run in parallel)

```
POST /v1/audio/transcriptions   file, language, response_format=json|text|srt|vtt|verbose_json
GET  /v1/models
```

```bash
curl -F file=@talk.mp3 -F language=th -F response_format=srt http://localhost:8200/v1/audio/transcriptions
```

```python
from openai import OpenAI
client = OpenAI(base_url="http://<host>:8200/v1", api_key="<key or anything>")
print(client.audio.transcriptions.create(model="whisper", file=open("talk.mp3", "rb"), language="th").text)
```

## 5. CLI

```bash
asr transcribe interview.mp3 -l th -f srt txt json -o out/
asr transcribe clip.wav --backend mlx           # force a backend
asr serve --port 8200                           # same as make serve
```

**Work through a whole set until it is done** (`asr batch`): folders are searched recursively, zips
are unpacked, outputs keep the folder structure, progress and ETA are printed per file, and
`out/_batch.json` records every file. Run the same command again after an interruption or a failure:
finished files are skipped and only the missing or failed ones are redone.

```bash
asr batch recordings/ more.zip -o out/ -l th -f txt srt -c 32 -w 8
#   [ 37/100] ok   day1/m37.wav  60s audio in 1.9s  (ok 37, failed 0, ETA 0.3 min)
#   finished in 0.4 min · 100 ok · 0 failed · 60.0 min of audio (146.5x real time)
asr batch recordings/ -o out/ --url http://gpu-box:8100/v1        # straight to a remote vLLM
asr batch recordings/ -o out/ --url http://gpu-box:8200/v1 --chunk 0 --key K   # via this server's /v1
```

`-c/--concurrency` is the number of requests in flight to the server, `-w/--workers` the number of files
worked on at the same time, `--retries` the retries per chunk on transient errors, `--force` redoes everything.

## 6. Concurrency and KV cache (sizing vLLM)

Two limits decide how many requests run at once:

1. **vLLM `--max-num-seqs`** (`VLLM_MAX_NUM_SEQS`, default 64): requests the GPU decodes together.
   More than this wait in vLLM's queue.
2. **`ASR_CONCURRENCY`** (default 16): requests this server keeps in flight to vLLM, across all
   users and files. Set it to `max-num-seqs`, or to `max-num-seqs / N` when N servers share one vLLM.

The **KV cache** only has to hold `max-num-seqs` requests. Whisper needs at most about 48 MiB per request
(448 decoder tokens plus cross-attention over 30 s of audio; vLLM's own figure for large-v3-turbo); in the
tests below it used about 31 MiB per running request. `deploy/run_vllm.sh` therefore reserves
`max-num-seqs × 48 MiB × 1.25` with `--kv-cache-memory` instead of a fraction of the GPU:

| `VLLM_MAX_NUM_SEQS` | KV cache reserved | good for |
|---:|---:|---|
| 8 | 1 GiB (minimum) | one user, lowest latency |
| 32 | 1.9 GiB | small team |
| **64** | **3.75 GiB** | **default: full throughput on one GPU** |
| 128 | 7.5 GiB | many clients, latency not critical |

```bash
VLLM_MAX_NUM_SEQS=64 bash deploy/run_vllm.sh            # KV sized automatically (3.75 GiB)
VLLM_MAX_NUM_SEQS=128 VLLM_KV_CACHE_GB=8 bash deploy/run_vllm.sh   # force a size
docker logs asr-vllm | grep "Maximum concurrency"        # must be >= max-num-seqs
# then in .env of the web UI:  ASR_CONCURRENCY=64
```

**Measured** on a DGX Spark (GB10), whisper-large-v3-turbo, Thai, 20 s clips
(`asr bench --url http://127.0.0.1:8100/v1 --file th_60s.wav -c 8 16 32 64 96 128`):

| concurrent | audio seconds per second | p50 latency | p95 latency | KV cache used |
|---:|---:|---:|---:|---:|
| 1 | 38.6 | 0.52 s | 0.52 s | 0.2 % |
| 8 | 161 | 0.98 s | 1.20 s | 3.4 % |
| 16 | 200 | 1.60 s | 1.74 s | 6.9 % |
| 32 | 219 | 2.90 s | 3.96 s | 13.7 % |
| 64 | 233 | 5.29 s | 8.26 s | 27.3 % |
| 128 | 239 | 9.86 s | 17.25 s | 53.0 % |

(KV % is of the 7.5 GiB cache used for this sweep.) Throughput levels off at about 32–64 requests:
the GPU is busy and more concurrency only adds waiting time. Before this change the server ran with
`--max-num-seqs 8` and a 15.4 GiB KV cache, of which 1.7 % was used; the web UI sent at most 2 requests
at once. End to end, a zip of 100 recordings (60 min of Thai audio) uploaded to `/api/jobs` finished in
24.5 s with `ASR_CONCURRENCY=32` (147× real time), and `asr batch` on the same 100 files took 0.4 min.
A larger `--max-num-batched-tokens 32768` was slightly slower (208 vs 219 audio s/s at 32), so the default
is kept. Measure your own GPU with `make bench FILE=some.wav`.

## 7. Development

```bash
make dev        # UI with the fake backend and auto-reload, no model needed
make test       # pytest: chunker, formats, API, zip batches, concurrency limit, retries, batch CLI
```

Layout: `asr_app/audio.py` (ffmpeg, silence-aware chunking) · `asr_app/backends/` (engines + `LimitedBackend`:
global concurrency cap and retries) · `asr_app/transcribe.py` (pipeline, parallel chunks) · `asr_app/jobs.py`
(queue, batches) · `asr_app/archive.py` (zip in/out) · `asr_app/server.py` (FastAPI) ·
`asr_app/static/index.html` (UI) · `asr_app/cli.py` (`serve`, `transcribe`, `batch`, `bench`) · `deploy/`
(vLLM script, systemd unit, launchd plist) · `docker-compose.yml`.

## 8. Notes and limits

- Timestamps come from chunk boundaries (vLLM returns one segment per request); with `ASR_CHUNK_S=20`
  subtitles are at most ~20 s long. The `mlx`/`whisper` backends return Whisper's own finer segments.
- `whisper-large-v3-turbo` cannot translate to English; use `whisper-large-v3` for `/v1/audio/translations`.
- The official vLLM image has no `librosa`/`soundfile`; `deploy/run_vllm.sh` and the compose file install
  them once into a small volume (`asr-vllm-pydeps`) and start vLLM from that venv. Without this every
  upload fails with `Invalid or unsupported audio file`.
- vLLM limits a single upload to `VLLM_MAX_AUDIO_CLIP_FILESIZE_MB` (set to 200 in the deploy script);
  each request carries one ~20 s chunk (a few hundred kB), so this only matters with `ASR_CHUNK_S=0`.
- Jobs live in memory; restart the UI and the list is empty (uploads stay in `ASR_DATA_DIR`). For sets that
  must survive restarts use `asr batch`, which keeps its state in `out/_batch.json`.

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
ผลลัพธ์ดาวน์โหลดเป็น TXT / SRT / VTT / JSON ได้ อัปโหลดไฟล์ **ZIP** ได้ (ไฟล์เสียงข้างในจะกลายเป็นชุดงานเดียว)
แล้วกด **Download all (ZIP)** เพื่อโหลดผลทั้งหมดกลับเป็นไฟล์เดียว

**ทยอยทำทั้งชุดจนครบ** (เช่น 100 ไฟล์) ด้วยคำสั่ง
`asr batch โฟลเดอร์/ ไฟล์.zip -o out/ -l th -f txt srt -c 32`
ถ้าหยุดกลางทางหรือมีไฟล์ล้มเหลว สั่งคำสั่งเดิมซ้ำได้เลย ไฟล์ที่เสร็จแล้วจะถูกข้าม ทำต่อเฉพาะที่เหลือ
สถานะทุกไฟล์อยู่ใน `out/_batch.json`

**เปิดเป็น API ให้คนอื่นใช้**
- `POST /api/jobs` (ส่งไฟล์หรือ zip แล้วค่อยดึงผล) และ `POST /v1/audio/transcriptions` (แบบเดียวกับ OpenAI ใช้ OpenAI SDK ได้)
- ตั้ง `ASR_API_KEYS=key1,key2` ใน `.env` ถ้าต้องการให้ต้องใส่คีย์

**ตั้งจำนวนงานพร้อมกัน (concurrency)**
- `VLLM_MAX_NUM_SEQS` = จำนวนคำขอที่ GPU ถอดพร้อมกัน (ค่าเริ่มต้น 64) สคริปต์จะคำนวณขนาด KV cache ให้เอง
  = จำนวน × 48 MiB × 1.25 (64 → 3.75 GiB)
- `ASR_CONCURRENCY` = จำนวนคำขอที่เว็บนี้ส่งไปพร้อมกัน (ทุกผู้ใช้รวมกัน) ตั้งเท่ากับ `VLLM_MAX_NUM_SEQS`
  หรือหารตามจำนวนเว็บที่ใช้ vLLM ตัวเดียวกัน
- ผลวัดจริงบน DGX Spark: ความเร็วเต็มที่ประมาณ 220–240 วินาทีเสียงต่อวินาที ที่ 32–64 คำขอพร้อมกัน
  มากกว่านั้นได้ความเร็วเพิ่มน้อยมาก แต่รอนานขึ้น (ตารางในหัวข้อ 6)
- ZIP 100 ไฟล์ (เสียงไทยรวม 60 นาที) ถอดเสร็จใน 24.5 วินาที

---

## License · ใบอนุญาต

© 2026 **The Frontier Company Limited**. All rights reserved. Licensed under the
[PolyForm Noncommercial License 1.0.0](LICENSE).

- **Free for noncommercial use**: personal use, study, research, education, charities, public and government institutions.
- **Commercial use requires prior written permission from The Frontier Company Limited**: use inside a for-profit
  business, a paid or hosted service, or a commercial product. Contact: https://github.com/TheFrontier-AI

ใช้ได้ฟรีเพื่อการส่วนตัว การศึกษา การวิจัย องค์กรไม่แสวงหากำไร และหน่วยงานรัฐ
**ห้ามนำไปใช้เชิงพาณิชย์ หากไม่ได้รับอนุญาตเป็นลายลักษณ์อักษรจาก The Frontier Company Limited**
(รวมถึงการใช้ในบริษัทที่แสวงหากำไร การให้บริการแบบเสียเงินหรือแบบโฮสต์ และการนำไปรวมในผลิตภัณฑ์เชิงพาณิชย์)
