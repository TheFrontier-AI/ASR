"""In-memory job queue with a small thread pool; one job per uploaded file."""
from __future__ import annotations

import threading
import time
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from .backends.base import Backend
from .formats import Transcript
from .transcribe import transcribe_file


@dataclass
class Job:
    id: str
    filename: str
    path: Path
    language: str | None
    status: str = "queued"        # queued | running | done | error
    progress: float = 0.0
    message: str = "queued"
    created: float = field(default_factory=time.time)
    started: float | None = None
    finished: float | None = None
    result: Transcript | None = None
    error: str | None = None
    size: int = 0

    def public(self, with_result: bool = True) -> dict:
        d = {"id": self.id, "filename": self.filename, "language": self.language, "status": self.status,
             "progress": round(self.progress, 3), "message": self.message, "created": self.created,
             "started": self.started, "finished": self.finished, "error": self.error, "size": self.size,
             "elapsed": round((self.finished or time.time()) - (self.started or time.time()), 1) if self.started else None}
        if with_result and self.result:
            d["result"] = self.result.to_dict()
        return d


class JobQueue:
    def __init__(self, backend: Backend, workers: int = 2, chunk_s: float = 20.0):
        self.backend = backend
        self.chunk_s = chunk_s
        self.pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="asr")
        self.jobs: dict[str, Job] = {}
        self.lock = threading.Lock()

    def submit(self, path: Path, filename: str, language: str | None, size: int = 0) -> Job:
        job = Job(id=uuid.uuid4().hex[:12], filename=filename, path=path, language=language, size=size)
        with self.lock:
            self.jobs[job.id] = job
        self.pool.submit(self._run, job)
        return job

    def _run(self, job: Job) -> None:
        job.status, job.started, job.message = "running", time.time(), "starting"

        def cb(frac: float, msg: str) -> None:
            job.progress, job.message = frac, msg

        try:
            job.result = transcribe_file(job.path, self.backend, job.language, self.chunk_s, cb)
            job.status, job.progress, job.message = "done", 1.0, "done"
        except Exception as e:  # noqa: BLE001
            job.status, job.error, job.message = "error", f"{type(e).__name__}: {e}", "failed"
            traceback.print_exc()
        finally:
            job.finished = time.time()

    def get(self, job_id: str) -> Job | None:
        return self.jobs.get(job_id)

    def list(self) -> list[Job]:
        return sorted(self.jobs.values(), key=lambda j: j.created, reverse=True)

    def delete(self, job_id: str) -> bool:
        with self.lock:
            job = self.jobs.pop(job_id, None)
        if job is None:
            return False
        try:
            job.path.unlink(missing_ok=True)
        except OSError:
            pass
        return True
