# Copyright (c) 2026 The Frontier Company Limited. All rights reserved.
# Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE). Commercial use requires written permission from The Frontier Company Limited.
"""FastAPI app: web UI + JSON API + OpenAI-compatible endpoint.

Web/JSON API (asynchronous: upload, then poll)
  POST /api/jobs                    multipart: files (audio, video or .zip; repeatable), language, name
                                    -> one batch per upload, one job per media file (zips are unpacked)
  GET  /api/jobs[?batch=ID]         jobs (no transcripts)
  GET  /api/jobs/{id}               one job with transcript
  GET  /api/jobs/{id}/download?format=txt|srt|vtt|json
  DELETE /api/jobs/{id}
  GET  /api/batches                 all batches with counts
  GET  /api/batches/{id}            batch progress + its jobs
  GET  /api/batches/{id}/download?formats=txt,srt   ZIP of every finished transcript (+ _summary.json)
  DELETE /api/batches/{id}
  GET  /api/download?formats=txt    ZIP of every finished job on the server
  GET  /api/health                  backend, concurrency, queue counts (no key needed)

OpenAI-compatible (synchronous: the response is the transcript)
  POST /v1/audio/transcriptions     file, language, response_format=json|text|srt|vtt|verbose_json
  GET  /v1/models

With ASR_API_KEYS set, /api/* (except health) and /v1/* need `Authorization: Bearer <key>`,
`X-API-Key: <key>` or `?key=<key>`.
"""
from __future__ import annotations

import shutil
import time
import uuid
from pathlib import Path

from fastapi import APIRouter, Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from . import __version__
from .archive import ArchiveError, extract_media, is_media, results_zip, safe_name
from .backends import make_backend
from .config import Settings
from .formats import FORMATS, Transcript, render
from .jobs import JobQueue
from .transcribe import transcribe_file

STATIC = Path(__file__).parent / "static"
LANGUAGES = {"auto": "Auto detect", "th": "ไทย (Thai)", "en": "English", "ja": "日本語", "zh": "中文",
             "ko": "한국어", "vi": "Tiếng Việt", "id": "Bahasa Indonesia", "ms": "Bahasa Melayu",
             "de": "Deutsch", "fr": "Français", "es": "Español"}


def _formats(raw: str) -> list[str]:
    fmts = [f.strip().lower() for f in raw.split(",") if f.strip()] or ["txt"]
    bad = [f for f in fmts if f not in FORMATS]
    if bad:
        raise HTTPException(400, f"unknown format {bad[0]!r}; choose from {', '.join(FORMATS)}")
    return fmts


def _zip_response(data: bytes, name: str) -> Response:
    return Response(data, media_type="application/zip",
                    headers={"Content-Disposition": f'attachment; filename="{name}.zip"'})


def create_app(settings: Settings | None = None) -> FastAPI:
    s = settings or Settings.from_env()
    backend = make_backend(s)
    queue = JobQueue(backend, workers=s.workers, chunk_s=s.chunk_s, parallel=s.concurrency,
                     keep_jobs=s.keep_jobs)
    uploads = s.data_dir / "uploads"
    uploads.mkdir(parents=True, exist_ok=True)

    app = FastAPI(title="ASR", version=__version__,
                  description="Whisper speech-to-text: batch jobs (/api) and an OpenAI-compatible endpoint (/v1).")
    app.state.settings, app.state.queue, app.state.backend = s, queue, backend
    app.add_middleware(CORSMiddleware, allow_origins=list(s.cors_origins), allow_methods=["*"],
                       allow_headers=["*"], expose_headers=["Content-Disposition"])

    def require_key(request: Request) -> None:
        if not s.api_keys:
            return
        auth = request.headers.get("authorization", "")
        key = (auth[7:].strip() if auth.lower().startswith("bearer ") else "") \
            or request.headers.get("x-api-key", "") or request.query_params.get("key", "")
        if key not in s.api_keys:
            raise HTTPException(401, "missing or invalid API key", headers={"WWW-Authenticate": "Bearer"})

    api = APIRouter(prefix="/api", dependencies=[Depends(require_key)])
    v1 = APIRouter(prefix="/v1", dependencies=[Depends(require_key)])

    async def save_upload(up: UploadFile, dest: Path, limit_mb: int) -> int:
        size, limit = 0, limit_mb * 1024 * 1024
        with open(dest, "wb") as f:
            while chunk := await up.read(1 << 20):
                size += len(chunk)
                if size > limit:
                    f.close()
                    dest.unlink(missing_ok=True)
                    raise HTTPException(413, f"{up.filename} exceeds {limit_mb} MB")
                f.write(chunk)
        return size

    # ---------------------------------------------------------------- web UI + health
    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(STATIC / "index.html")

    @app.get("/api/health")
    def health():
        h = backend.health()
        h.update({"version": __version__, "chunk_s": s.chunk_s, "workers": s.workers,
                  "languages": LANGUAGES, "max_upload_mb": s.max_upload_mb, "max_zip_mb": s.max_zip_mb,
                  "auth_required": bool(s.api_keys), "queue": queue.stats()})
        return h

    # ---------------------------------------------------------------- jobs and batches
    @api.post("/jobs")
    @api.post("/batches")
    async def create_jobs(files: list[UploadFile] = File(...), language: str = Form("auto"),
                          name: str = Form("")):
        if language not in LANGUAGES:
            raise HTTPException(400, f"unknown language {language!r}")
        lang = None if language == "auto" else language
        stamp = f"{int(time.time())}_{uuid.uuid4().hex[:6]}"
        staged: list[tuple[str, Path, int]] = []          # (display name, path, size)
        skipped: list[str] = []
        for up in files:
            fname = up.filename or "audio"
            if fname.lower().endswith(".zip") or up.content_type in ("application/zip", "application/x-zip-compressed"):
                zpath = uploads / f"{stamp}_{safe_name(fname)}"
                await save_upload(up, zpath, s.max_zip_mb)
                try:
                    members = await run_in_threadpool(
                        extract_media, zpath, uploads / f"{stamp}_{safe_name(Path(fname).stem)}",
                        s.max_zip_files - len(staged), s.max_zip_mb * 1024 * 1024)
                except ArchiveError as e:
                    raise HTTPException(400, str(e)) from e
                finally:
                    zpath.unlink(missing_ok=True)
                prefix = Path(fname).stem   # zipping folder "calls" gives "calls/..." entries already
                staged += [(d if d.startswith(prefix + "/") else f"{prefix}/{d}", p, n) for d, p, n in members]
                continue
            if not is_media(fname) and not (up.content_type or "").startswith(("audio/", "video/")):
                skipped.append(fname)
            dest = uploads / f"{stamp}_{uuid.uuid4().hex[:4]}_{safe_name(fname)}"
            size = await save_upload(up, dest, s.max_upload_mb)
            if size == 0:
                dest.unlink(missing_ok=True)
                continue
            staged.append((fname, dest, size))
        if not staged:
            raise HTTPException(400, "no audio received")
        batch = queue.new_batch(name or (staged[0][0].split("/")[0] if len(staged) > 1 else staged[0][0]))
        jobs = [queue.submit(p, d, lang, n, batch=batch.id).public(with_result=False) for d, p, n in staged]
        return {"batch": queue.batch_public(batch.id, with_jobs=False), "jobs": jobs,
                "note": f"not recognised as media, sent anyway: {', '.join(skipped)}" if skipped else None}

    @api.get("/jobs")
    def list_jobs(batch: str | None = None):
        return {"jobs": [j.public(with_result=False) for j in queue.list(batch)]}

    @api.get("/jobs/{job_id}")
    def get_job(job_id: str):
        job = queue.get(job_id)
        if not job:
            raise HTTPException(404, "no such job")
        return job.public()

    @api.get("/jobs/{job_id}/download")
    def download(job_id: str, format: str = "txt"):
        job = queue.get(job_id)
        if not job or not job.result:
            raise HTTPException(404, "no transcript for this job")
        try:
            body, mime = render(job.result, format)
        except ValueError as e:
            raise HTTPException(400, str(e)) from e
        name = Path(job.filename).stem + "." + format
        return PlainTextResponse(body, media_type=mime,
                                 headers={"Content-Disposition": f'attachment; filename="{safe_name(name)}"'})

    @api.delete("/jobs/{job_id}")
    def delete_job(job_id: str):
        if not queue.delete(job_id):
            raise HTTPException(404, "no such job")
        return JSONResponse({"deleted": job_id})

    @api.get("/batches")
    def list_batches():
        return {"batches": queue.batches_public()}

    @api.get("/batches/{batch_id}")
    def get_batch(batch_id: str):
        b = queue.batch_public(batch_id)
        if not b:
            raise HTTPException(404, "no such batch")
        return b

    @api.get("/batches/{batch_id}/download")
    def download_batch(batch_id: str, formats: str = "txt"):
        b = queue.batch(batch_id)
        if not b:
            raise HTTPException(404, "no such batch")
        items = [(j.filename, j.result, j.error) for j in queue.batch_jobs(batch_id)]
        return _zip_response(results_zip(items, _formats(formats)), safe_name(b.name or batch_id, 60))

    @api.delete("/batches/{batch_id}")
    def delete_batch(batch_id: str):
        if not queue.delete_batch(batch_id):
            raise HTTPException(404, "no such batch")
        return {"deleted": batch_id}

    @api.get("/download")
    def download_all(formats: str = "txt"):
        jobs = sorted(queue.list(), key=lambda j: j.created)
        items = [(j.filename, j.result, j.error) for j in jobs if j.status in ("done", "error")]
        if not items:
            raise HTTPException(404, "no finished jobs")
        return _zip_response(results_zip(items, _formats(formats)), "transcripts")

    # ---------------------------------------------------------------- OpenAI-compatible
    @v1.get("/models")
    def models():
        return {"object": "list", "data": [{"id": backend.model or s.model_name(), "object": "model",
                                            "owned_by": "asr"}]}

    @v1.post("/audio/transcriptions")
    async def openai_transcriptions(file: UploadFile = File(...), model: str = Form(""),
                                    language: str = Form(""), response_format: str = Form("json"),
                                    prompt: str = Form(""), temperature: float = Form(0.0)):
        fmt = response_format.lower()
        if fmt not in ("json", "text", "srt", "vtt", "verbose_json"):
            raise HTTPException(400, f"unsupported response_format {response_format!r}")
        tmpdir = uploads / f"v1_{uuid.uuid4().hex}"
        tmpdir.mkdir()
        try:
            src = tmpdir / safe_name(file.filename or "audio.wav")
            await save_upload(file, src, s.max_upload_mb)
            t: Transcript = await run_in_threadpool(
                transcribe_file, src, backend, language or None, s.chunk_s, None, prompt or None, s.concurrency)
        except HTTPException:
            raise
        except Exception as e:  # noqa: BLE001
            raise HTTPException(502, f"{type(e).__name__}: {e}") from e
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)
        if fmt == "text":
            return PlainTextResponse(t.text.strip() + "\n")
        if fmt in ("srt", "vtt"):
            body, mime = render(t, fmt)
            return PlainTextResponse(body, media_type=mime)
        if fmt == "json":
            return {"text": t.text}
        return {"task": "transcribe", "language": t.language, "duration": t.duration, "text": t.text,
                "segments": [{"id": i, "start": sg.start, "end": sg.end, "text": sg.text}
                             for i, sg in enumerate(t.segments)]}

    app.include_router(api)
    app.include_router(v1)
    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app


def factory() -> FastAPI:
    return create_app()

