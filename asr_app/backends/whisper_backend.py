# Copyright (c) 2026 The Frontier Company Limited. All rights reserved.
# Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE). Commercial use requires written permission from The Frontier Company Limited.
"""openai-whisper backend (reference implementation, CPU or CUDA)."""
from __future__ import annotations

from pathlib import Path

from ..formats import Segment, Transcript
from .base import Backend, BackendError


class WhisperBackend(Backend):
    name = "whisper"
    native_long_audio = True

    def __init__(self, model: str):
        try:
            import torch
            import whisper
        except ImportError as e:
            raise BackendError("openai-whisper is not installed: pip install 'asr-webui[whisper]'") from e
        self.model = model
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self._m = whisper.load_model(model, device=self.device)

    def transcribe(self, wav_path: Path, language=None, prompt=None) -> Transcript:
        kw = {"fp16": self.device == "cuda", "temperature": 0.0}
        if language and language != "auto":
            kw["language"] = language
        if prompt:
            kw["initial_prompt"] = prompt
        out = self._m.transcribe(str(wav_path), **kw)
        segs = [Segment(float(s["start"]), float(s["end"]), s["text"]) for s in out.get("segments", [])]
        return Transcript(text=out.get("text", "").strip(), segments=segs,
                          language=out.get("language") or language, model=self.model)
