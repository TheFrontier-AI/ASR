# Copyright (c) 2026 The Frontier Company Limited. All rights reserved.
# Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE). Commercial use requires written permission from The Frontier Company Limited.
"""mlx-whisper backend: runs Whisper on Apple Silicon (pip install 'asr-webui[mlx]')."""
from __future__ import annotations

from pathlib import Path

from ..formats import Segment, Transcript
from .base import Backend, BackendError


class MLXBackend(Backend):
    name = "mlx"
    native_long_audio = True

    def __init__(self, model: str):
        try:
            import mlx_whisper  # noqa: F401
        except ImportError as e:
            raise BackendError("mlx-whisper is not installed: pip install 'asr-webui[mlx]' (Apple Silicon only)") from e
        self.model = model

    def transcribe(self, wav_path: Path, language=None, prompt=None) -> Transcript:
        import mlx_whisper
        kw = {"path_or_hf_repo": self.model, "word_timestamps": False}
        if language and language != "auto":
            kw["language"] = language
        if prompt:
            kw["initial_prompt"] = prompt
        out = mlx_whisper.transcribe(str(wav_path), **kw)
        segs = [Segment(float(s["start"]), float(s["end"]), s["text"]) for s in out.get("segments", [])]
        return Transcript(text=out.get("text", "").strip(), segments=segs,
                          language=out.get("language") or language, model=self.model)
