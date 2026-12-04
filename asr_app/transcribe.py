# Copyright (c) 2026 The Frontier Company Limited. All rights reserved.
# Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE). Commercial use requires written permission from The Frontier Company Limited.
"""Pipeline: any media file -> 16 kHz wav -> (chunks) -> backend -> merged Transcript."""
from __future__ import annotations

import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable

from .audio import duration_s, plan_chunks, read_wav, slice_chunk, to_wav16k, write_wav
from .backends.base import Backend
from .formats import Segment, Transcript

ProgressCb = Callable[[float, str], None]  # fraction 0..1, message


def transcribe_file(src: Path, backend: Backend, language: str | None = None,
                    chunk_s: float = 20.0, progress: ProgressCb | None = None,
                    initial_prompt: str | None = None, parallel: int = 1) -> Transcript:
    """`parallel` > 1 sends that many chunks of this file at once. Only used when the backend
    takes no prompt (vLLM), since prompting makes each chunk depend on the previous one."""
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
        pieces = [write_wav(slice_chunk(samples, ch), tmp / f"chunk_{i:04d}.wav") for i, ch in enumerate(chunks)]
        lang = language if language and language != "auto" else None
        parts: list[Transcript | None] = [None] * len(chunks)

        if parallel > 1 and not backend.supports_prompt and len(chunks) > 1:
            # Language detection on the first chunk, then the rest in parallel with that language.
            report(0.05, f"chunk 1/{len(chunks)}")
            parts[0] = backend.transcribe(pieces[0], lang, initial_prompt)
            lang = lang or parts[0].language
            done, lock = [1], threading.Lock()

            def one(i: int) -> None:
                parts[i] = backend.transcribe(pieces[i], lang, None)
                with lock:
                    done[0] += 1
                    report(0.05 + 0.9 * done[0] / len(chunks), f"{done[0]}/{len(chunks)} chunks")

            with ThreadPoolExecutor(max_workers=min(parallel, len(chunks) - 1)) as ex:
                list(ex.map(one, range(1, len(chunks))))  # re-raises the first failure
        else:
            prompt = initial_prompt
            for i, ch in enumerate(chunks):
                report(0.05 + 0.9 * i / len(chunks), f"chunk {i + 1}/{len(chunks)} ({ch.start_s:.0f}-{ch.end_s:.0f}s)")
                part = backend.transcribe(pieces[i], lang, prompt)
                parts[i] = part
                if part.language and not lang:
                    lang = part.language  # keep language stable across chunks once detected
                # Condition the next chunk on the tail of what was just heard (OpenAI-style prompt);
                # skipped for backends where the prompt hurts (vLLM).
                if backend.supports_prompt and part.text:
                    prompt = part.text[-200:]

        texts: list[str] = []
        segments: list[Segment] = []
        for ch, part in zip(chunks, parts):
            if part is None or not part.text:
                continue
            texts.append(part.text)
            if part.segments:
                for sg in part.segments:
                    segments.append(Segment(ch.start_s + sg.start, min(ch.start_s + sg.end, ch.end_s), sg.text))
            else:
                segments.append(Segment(ch.start_s, ch.end_s, part.text))
        lang = lang or next((p.language for p in parts if p and p.language), None)
        report(1.0, "done")
        return Transcript(text=" ".join(texts).strip(), segments=segments, language=lang,
                          duration=total, model=backend.model, file=src.name)
