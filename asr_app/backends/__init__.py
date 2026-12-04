# Copyright (c) 2026 The Frontier Company Limited. All rights reserved.
# Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE). Commercial use requires written permission from The Frontier Company Limited.
"""Transcription backends. Each exposes transcribe(wav_path, language, prompt) -> Transcript."""
from __future__ import annotations

from ..config import Settings
from .base import Backend, BackendError, LimitedBackend


def make_backend(s: Settings, limited: bool = True) -> Backend:
    """The configured backend, wrapped in a LimitedBackend (global concurrency cap + retries).
    Local engines (mlx, whisper) run one request at a time whatever ASR_CONCURRENCY says."""
    b = _raw_backend(s)
    if not limited:
        return b
    conc = s.concurrency if s.backend in ("vllm", "fake") else 1
    return LimitedBackend(b, concurrency=conc, retries=s.retries)


def _raw_backend(s: Settings) -> Backend:
    if s.backend == "vllm":
        from .vllm_backend import VLLMBackend
        b = VLLMBackend(s.vllm_base_url, s.vllm_model, s.vllm_api_key, max_connections=s.concurrency + 4)
        b.supports_prompt = s.vllm_use_prompt
        return b
    if s.backend == "mlx":
        from .mlx_backend import MLXBackend
        return MLXBackend(s.mlx_model)
    if s.backend == "whisper":
        from .whisper_backend import WhisperBackend
        return WhisperBackend(s.whisper_model)
    if s.backend == "fake":
        from .fake_backend import FakeBackend
        return FakeBackend()
    raise BackendError(f"unknown ASR_BACKEND={s.backend!r} (vllm | mlx | whisper | fake)")


__all__ = ["Backend", "BackendError", "LimitedBackend", "make_backend"]
