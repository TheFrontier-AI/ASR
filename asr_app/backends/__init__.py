"""Transcription backends. Each exposes transcribe(wav_path, language, prompt) -> Transcript."""
from __future__ import annotations

from ..config import Settings
from .base import Backend, BackendError


def make_backend(s: Settings) -> Backend:
    if s.backend == "vllm":
        from .vllm_backend import VLLMBackend
        b = VLLMBackend(s.vllm_base_url, s.vllm_model, s.vllm_api_key)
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


__all__ = ["Backend", "BackendError", "make_backend"]
