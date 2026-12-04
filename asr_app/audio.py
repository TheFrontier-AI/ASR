# Copyright (c) 2026 The Frontier Company Limited. All rights reserved.
# Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE). Commercial use requires written permission from The Frontier Company Limited.
"""Audio helpers: ffmpeg conversion, duration, silence-aware chunking.

Everything is converted to 16 kHz mono PCM WAV first (what Whisper expects),
then optionally split into chunks whose boundaries sit on the quietest moment
near the target length, so words are not cut in half.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SR = 16000


class AudioError(RuntimeError):
    pass


def require_ffmpeg() -> None:
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        raise AudioError("ffmpeg/ffprobe not found. macOS: brew install ffmpeg; Ubuntu: apt install ffmpeg")


def to_wav16k(src: Path, dst: Path) -> Path:
    """Decode any audio/video container to 16 kHz mono 16-bit WAV."""
    require_ffmpeg()
    dst.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
           "-i", str(src), "-vn", "-ac", "1", "-ar", str(SR), "-c:a", "pcm_s16le", "-f", "wav", str(dst)]
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        raise AudioError(f"ffmpeg failed on {src.name}: {p.stderr.strip()[:400]}")
    return dst


def duration_s(path: Path) -> float:
    require_ffmpeg()
    p = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                        "-of", "json", str(path)], capture_output=True, text=True)
    try:
        return float(json.loads(p.stdout)["format"]["duration"])
    except Exception:
        return 0.0


def read_wav(path: Path) -> np.ndarray:
    """Read a 16 kHz mono 16-bit WAV into float32 [-1, 1]."""
    with wave.open(str(path), "rb") as w:
        if w.getframerate() != SR or w.getnchannels() != 1 or w.getsampwidth() != 2:
            raise AudioError(f"{path.name} is not 16 kHz mono 16-bit; convert with to_wav16k first")
        data = w.readframes(w.getnframes())
    return np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0


def write_wav(samples: np.ndarray, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.clip(samples * 32768.0, -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())
    return path


@dataclass
class Chunk:
    index: int
    start_s: float
    end_s: float

    @property
    def duration(self) -> float:
        return self.end_s - self.start_s


def frame_rms(samples: np.ndarray, frame_ms: int = 20) -> np.ndarray:
    n = SR * frame_ms // 1000
    total = len(samples) // n * n
    if total == 0:
        return np.zeros(0, dtype=np.float32)
    frames = samples[:total].reshape(-1, n)
    return np.sqrt(np.mean(frames * frames, axis=1))


def plan_chunks(samples: np.ndarray, target_s: float = 20.0, search_s: float = 8.0,
                min_s: float = 4.0, frame_ms: int = 20) -> list[Chunk]:
    """Split into chunks of about target_s seconds, cutting at the quietest frame
    in the window [target - search_s, target] before each boundary.

    target_s <= 0 means one chunk for the whole signal.
    """
    total_s = len(samples) / SR
    if target_s <= 0 or total_s <= target_s + min_s:
        return [Chunk(0, 0.0, total_s)]
    rms = frame_rms(samples, frame_ms)
    fps = 1000 / frame_ms
    chunks: list[Chunk] = []
    start = 0.0
    idx = 0
    while total_s - start > target_s + min_s:
        hi = int((start + target_s) * fps)
        lo = int((start + max(min_s, target_s - search_s)) * fps)
        hi = min(hi, len(rms) - 1)
        if hi <= lo:
            cut = start + target_s
        else:
            # Smooth over 5 frames (100 ms) so a single quiet frame inside a word does not win.
            window = rms[lo:hi + 1]
            kernel = np.ones(5, dtype=np.float32) / 5
            smooth = np.convolve(window, kernel, mode="same")
            cut = (lo + int(np.argmin(smooth))) / fps
        chunks.append(Chunk(idx, start, cut))
        idx += 1
        start = cut
    chunks.append(Chunk(idx, start, total_s))
    return chunks


def slice_chunk(samples: np.ndarray, chunk: Chunk) -> np.ndarray:
    return samples[int(chunk.start_s * SR):int(chunk.end_s * SR)]
