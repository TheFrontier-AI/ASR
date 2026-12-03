"""FastAPI app: web UI + JSON API.

POST /api/jobs            multipart: files[] (one or many), language (auto|th|en|...)
GET  /api/jobs            all jobs (no transcripts)
GET  /api/jobs/{id}       one job with transcript
GET  /api/jobs/{id}/download?format=txt|srt|vtt|json
DELETE /api/jobs/{id}
GET  /api/health          backend status
"""
from __future__ import annotations

import re
import time
import uuid
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles

from . import __version__
from .backends import make_backend
from .config import Settings
from .formats import render
from .jobs import JobQueue

STATIC = Path(__file__).parent / "static"
LANGUAGES = {"auto": "Auto detect", "th": "ไทย (Thai)", "en": "English", "ja": "日本語", "zh": "中文",
             "ko": "한국어", "vi": "Tiếng Việt", "id": "Bahasa Indonesia", "ms": "Bahasa Melayu",
             "de": "Deutsch", "fr": "Français", "es": "Español"}


def create_app(settings: Settings | None = None) -> FastAPI:
    s = settings or Settings.from_env()
    backend = make_backend(s)
    queue = JobQueue(backend, workers=s.workers, chunk_s=s.chunk_s)
    uploads = s.data_dir / "uploads"
    uploads.mkdir(parents=True, exist_ok=True)

    app = FastAPI(title="ASR", version=__version__)
    app.state.settings, app.state.queue, app.state.backend = s, queue, backend

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(STATIC / "index.html")

    @app.get("/api/health")
    def health():
        h = backend.health()
        h.update({"version": __version__, "chunk_s": s.chunk_s, "workers": s.workers,
                  "languages": LANGUAGES, "max_upload_mb": s.max_upload_mb})
        return h

    @app.post("/api/jobs")
    async def create_jobs(request: Request, files: list[UploadFile] = File(...), language: str = Form("auto")):
        if language not in LANGUAGES:
            raise HTTPException(400, f"unknown language {language!r}")
        lang = None if language == "auto" else language
        created = []
        limit = s.max_upload_mb * 1024 * 1024
        for up in files:
            safe = re.sub(r"[^\w.\-]+", "_", up.filename or "audio")[:120] or "audio"
            dest = uploads / f"{int(time.time())}_{uuid.uuid4().hex[:6]}_{safe}"
            size = 0
            with open(dest, "wb") as f:
                while chunk := await up.read(1 << 20):
                    size += len(chunk)
                    if size > limit:
                        f.close(); dest.unlink(missing_ok=True)
                        raise HTTPException(413, f"{up.filename} exceeds {s.max_upload_mb} MB")
                    f.write(chunk)
            if size == 0:
                dest.unlink(missing_ok=True)
                continue
            job = queue.submit(dest, up.filename or safe, lang, size)
            created.append(job.public(with_result=False))
        if not created:
            raise HTTPException(400, "no audio received")
        return {"jobs": created}

    @app.get("/api/jobs")
    def list_jobs():
        return {"jobs": [j.public(with_result=False) for j in queue.list()]}

    @app.get("/api/jobs/{job_id}")
    def get_job(job_id: str):
        job = queue.get(job_id)
        if not job:
            raise HTTPException(404, "no such job")
        return job.public()

    @app.get("/api/jobs/{job_id}/download")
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
                                 headers={"Content-Disposition": f'attachment; filename="{name}"'})

    @app.delete("/api/jobs/{job_id}")
    def delete_job(job_id: str):
        if not queue.delete(job_id):
            raise HTTPException(404, "no such job")
        return JSONResponse({"deleted": job_id})

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app





def factory() -> FastAPI:
    return create_app()
