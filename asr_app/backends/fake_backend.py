# Copyright (c) 2026 The Frontier Company Limited. All rights reserved.
# Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE). Commercial use requires written permission from The Frontier Company Limited.
"""No-model backend for UI work and tests: returns the file name and duration."""
from __future__ import annotations

from pathlib import Path

from ..audio import duration_s
from ..formats import Segment, Transcript
from .base import Backend


class FakeBackend(Backend):
    name = "fake"
    model = "fake"
    supports_prompt = False   # behaves like vLLM: chunks are independent and may run in parallel

    def transcribe(self, wav_path: Path, language=None, prompt=None) -> Transcript:
        d = duration_s(wav_path)
        text = f"[fake transcript of {wav_path.stem}, {d:.1f}s, lang={language or 'auto'}]"
        return Transcript(text=text, segments=[Segment(0.0, d, text)], language=language or "en", duration=d)
