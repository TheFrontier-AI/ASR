# Copyright (c) 2026 The Frontier Company Limited. All rights reserved.
# Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE). Commercial use requires written permission from The Frontier Company Limited.
from __future__ import annotations

import random
import threading
import time
from abc import ABC, abstractmethod
from pathlib import Path

from ..formats import Transcript


class BackendError(RuntimeError):
    def __init__(self, msg: str, retryable: bool = False):
        super().__init__(msg)
        self.retryable = retryable


class Backend(ABC):
    name = "base"
    model = ""
    #: True when the backend returns usable segment timestamps for long audio on its own,
    #: so the pipeline may send the whole file instead of chunking.
    native_long_audio = False
    #: Whether to pass the previous chunk's text as the Whisper prompt. vLLM's Whisper prompt
    #: handling degrades output badly (repeated tokens, dropped text), so it is off there.
    supports_prompt = True

    @abstractmethod
    def transcribe(self, wav_path: Path, language: str | None = None,
                   prompt: str | None = None) -> Transcript: ...

    def health(self) -> dict:
        return {"backend": self.name, "model": self.model, "ok": True}


class LimitedBackend(Backend):
    """Wraps a backend: at most `concurrency` requests in flight across all jobs, and
    transient failures (connection errors, 429, 5xx) retried with exponential backoff."""

    def __init__(self, inner: Backend, concurrency: int = 16, retries: int = 3):
        self.inner = inner
        self.concurrency = max(1, concurrency)
        self.retries = max(0, retries)
        self._sem = threading.BoundedSemaphore(self.concurrency)
        self._lock = threading.Lock()
        self.in_flight = 0
        self.requests = 0
        self.retried = 0
        self.failed = 0

    # mirror the wrapped backend's identity and capabilities
    name = property(lambda self: self.inner.name)
    model = property(lambda self: self.inner.model)
    native_long_audio = property(lambda self: self.inner.native_long_audio)
    supports_prompt = property(lambda self: self.inner.supports_prompt)

    def health(self) -> dict:
        h = self.inner.health()
        h.update({"concurrency": self.concurrency, "in_flight": self.in_flight,
                  "requests": self.requests, "retried": self.retried, "failed": self.failed})
        return h

    def transcribe(self, wav_path: Path, language=None, prompt=None) -> Transcript:
        attempt = 0
        while True:
            with self._sem:
                with self._lock:
                    self.in_flight += 1
                    self.requests += 1
                try:
                    return self.inner.transcribe(wav_path, language, prompt)
                except BackendError as e:
                    if not e.retryable or attempt >= self.retries:
                        with self._lock:
                            self.failed += 1
                        raise
                finally:
                    with self._lock:
                        self.in_flight -= 1
            attempt += 1
            with self._lock:
                self.retried += 1
            time.sleep(min(30.0, 2 ** attempt) * (0.5 + random.random()))
