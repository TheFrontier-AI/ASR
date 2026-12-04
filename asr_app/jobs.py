# Copyright (c) 2026 The Frontier Company Limited. All rights reserved.
# Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE). Commercial use requires written permission from The Frontier Company Limited.
"""In-memory job queue: one job per file, files grouped into batches (one upload = one batch).

Files are processed by `workers` threads; each file's chunks go out in parallel, and the
backend's LimitedBackend caps the total number of requests in flight (ASR_CONCURRENCY).
Hundreds of queued files simply wait their turn; finished jobs beyond `keep_jobs` are dropped
oldest first, together with their uploads.
"""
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
    batch: str | None = None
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
        d = {"id": self.id, "filename": self.filename, "language": self.language, "batch": self.batch,
             "status": self.status, "progress": round(self.progress, 3), "message": self.message,
             "created": self.created, "started": self.started, "finished": self.finished, "error": self.error,
             "size": self.size,
             "elapsed": round((self.finished or time.time()) - (self.started or time.time()), 1) if self.started else None}
        if with_result and self.result:
            d["result"] = self.result.to_dict()
        return d


@dataclass
class Batch:
    id: str
    name: str
    job_ids: list[str]
    created: float = field(default_factory=time.time)


class JobQueue:
    def __init__(self, backend: Backend, workers: int = 4, chunk_s: float = 20.0,
                 parallel: int = 1, keep_jobs: int = 5000):
        self.backend = backend
        self.chunk_s = chunk_s
        self.parallel = parallel
        self.keep_jobs = keep_jobs
        self.pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="asr")
        self.jobs: dict[str, Job] = {}
        self.batches: dict[str, Batch] = {}
        self.lock = threading.Lock()

    @staticmethod
    def new_id() -> str:
        return uuid.uuid4().hex[:12]

    def new_batch(self, name: str) -> Batch:
        b = Batch(id=self.new_id(), name=name, job_ids=[])
        with self.lock:
            self.batches[b.id] = b
        return b

    def submit(self, path: Path, filename: str, language: str | None, size: int = 0,
               batch: str | None = None) -> Job:
        job = Job(id=self.new_id(), filename=filename, path=path, language=language, size=size, batch=batch)
        with self.lock:
            self.jobs[job.id] = job
            if batch and batch in self.batches:
                self.batches[batch].job_ids.append(job.id)
        self.pool.submit(self._run, job)
        self._evict()
        return job

    def _run(self, job: Job) -> None:
        if job.id not in self.jobs:          # deleted while still queued
            return
        job.status, job.started, job.message = "running", time.time(), "starting"

        def cb(frac: float, msg: str) -> None:
            job.progress, job.message = frac, msg

        try:
            job.result = transcribe_file(job.path, self.backend, job.language, self.chunk_s, cb,
                                         parallel=self.parallel)
            job.status, job.progress, job.message = "done", 1.0, "done"
        except Exception as e:  # noqa: BLE001
            job.status, job.error, job.message = "error", f"{type(e).__name__}: {e}", "failed"
            traceback.print_exc()
        finally:
            job.finished = time.time()

    def get(self, job_id: str) -> Job | None:
        return self.jobs.get(job_id)

    def list(self, batch: str | None = None) -> list[Job]:
        jobs = list(self.jobs.values())
        if batch:
            jobs = [j for j in jobs if j.batch == batch]
        return sorted(jobs, key=lambda j: j.created, reverse=True)

    def batch(self, batch_id: str) -> Batch | None:
        return self.batches.get(batch_id)

    def batch_jobs(self, batch_id: str) -> list[Job]:
        b = self.batches.get(batch_id)
        return [self.jobs[i] for i in b.job_ids if i in self.jobs] if b else []

    def batch_public(self, batch_id: str, with_jobs: bool = True) -> dict | None:
        b = self.batches.get(batch_id)
        if not b:
            return None
        jobs = self.batch_jobs(batch_id)
        counts = {k: 0 for k in ("queued", "running", "done", "error")}
        for j in jobs:
            counts[j.status] += 1
        total = len(jobs)
        active = counts["queued"] + counts["running"]
        started = [j.started for j in jobs if j.started]
        finished = [j.finished for j in jobs if j.finished]
        end = max(finished) if (active == 0 and finished) else time.time()
        d = {"id": b.id, "name": b.name, "created": b.created, "total": total, **counts,
             "complete": total > 0 and active == 0,
             "progress": round(sum(1.0 if j.status == "error" else j.progress for j in jobs) / total, 3) if total else 0.0,
             "elapsed": round(end - min(started), 1) if started else None,
             "audio_seconds": round(sum(j.result.duration for j in jobs if j.result), 1)}
        if with_jobs:
            d["jobs"] = [j.public(with_result=False) for j in sorted(jobs, key=lambda j: j.created)]
        return d

    def batches_public(self) -> list[dict]:
        return [self.batch_public(b, with_jobs=False) for b in
                sorted(self.batches, key=lambda i: self.batches[i].created, reverse=True)]

    def stats(self) -> dict:
        c = {k: 0 for k in ("queued", "running", "done", "error")}
        for j in list(self.jobs.values()):
            c[j.status] += 1
        return c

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

    def delete_batch(self, batch_id: str) -> bool:
        with self.lock:
            b = self.batches.pop(batch_id, None)
        if not b:
            return False
        for i in b.job_ids:
            self.delete(i)
        return True

    def _evict(self) -> None:
        if len(self.jobs) <= self.keep_jobs:
            return
        finished = sorted((j for j in list(self.jobs.values()) if j.status in ("done", "error")),
                          key=lambda j: j.finished or 0)
        for j in finished[: len(self.jobs) - self.keep_jobs]:
            self.delete(j.id)
