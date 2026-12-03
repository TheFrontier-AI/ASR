"""Pipeline: any media file -> 16 kHz wav -> (chunks) -> backend -> merged Transcript."""
from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Callable

from .audio import duration_s, plan_chunks, read_wav, slice_chunk, to_wav16k, write_wav
from .backends.base import Backend
from .formats import Segment, Transcript

ProgressCb = Callable[[float, str], None]  # fraction 0..1, message


def transcribe_file(src: Path, backend: Backend, language: str | None = None,
                    chunk_s: float = 20.0, progress: ProgressCb | None = None,
                    initial_prompt: str | None = None) -> Transcript:
    report = progress or (lambda f, m: None)
    src = Path(src)
    with tempfile.TemporaryDirectory(prefix="asr_") as td:
        tmp = Path(td)
        report(0.02, "converting audio")
        wav = to_wav16k(src, tmp / "input.wav")
        total = duration_s(wav)

        if chunk_s <= 0 or backend.native_long_audio:
            report(0.1, "transcribing")
            t = backend.transcribe(wav, language, initial_prompt)
            t.duration = t.duration or total
            t.file, t.model = src.name, t.model or backend.model
            if not t.segments and t.text:
                t.segments = [Segment(0.0, total, t.text)]
            report(1.0, "done")
            return t

        samples = read_wav(wav)
        chunks = plan_chunks(samples, target_s=chunk_s)
        texts: list[str] = []
        segments: list[Segment] = []
        lang = language if language and language != "auto" else None
        prompt = initial_prompt
        for i, ch in enumerate(chunks):
            report(0.05 + 0.9 * i / len(chunks), f"chunk {i + 1}/{len(chunks)} ({ch.start_s:.0f}-{ch.end_s:.0f}s)")
            piece = write_wav(slice_chunk(samples, ch), tmp / f"chunk_{i:04d}.wav")
            part = backend.transcribe(piece, lang, prompt)
            if part.language and not lang:
                lang = part.language  # keep language stable across chunks once detected
            if part.text:
                texts.append(part.text)
                if part.segments:
                    for s in part.segments:
                        segments.append(Segment(ch.start_s + s.start, min(ch.start_s + s.end, ch.end_s), s.text))
                else:
                    segments.append(Segment(ch.start_s, ch.end_s, part.text))
                # Condition the next chunk on the tail of what was just heard (OpenAI-style prompt);
                # skipped for backends where the prompt hurts (vLLM).
                if backend.supports_prompt:
                    prompt = part.text[-200:]
        report(1.0, "done")
        return Transcript(text=" ".join(texts).strip(), segments=segments, language=lang,
                          duration=total, model=backend.model, file=src.name)
