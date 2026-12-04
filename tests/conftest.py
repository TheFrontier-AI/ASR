# Copyright (c) 2026 The Frontier Company Limited. All rights reserved.
# Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE). Commercial use requires written permission from The Frontier Company Limited.
import os
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from asr_app.audio import SR, write_wav  # noqa: E402


def tone_with_gaps(total_s: float, gap_every_s: float = 7.0, gap_s: float = 0.4) -> np.ndarray:
    """A 440 Hz tone with short silent gaps so the chunker has quiet spots to cut on."""
    t = np.arange(int(total_s * SR)) / SR
    y = 0.3 * np.sin(2 * np.pi * 440 * t).astype(np.float32)
    g = int(gap_every_s * SR)
    for s in range(g, len(y), g):
        y[s:s + int(gap_s * SR)] = 0.0
    return y


@pytest.fixture
def wav_60s(tmp_path):
    return write_wav(tone_with_gaps(60.0), tmp_path / "sixty.wav")


@pytest.fixture
def wav_5s(tmp_path):
    return write_wav(tone_with_gaps(5.0), tmp_path / "five.wav")


@pytest.fixture
def fake_env(tmp_path, monkeypatch):
    monkeypatch.setenv("ASR_BACKEND", "fake")
    monkeypatch.setenv("ASR_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("ASR_CHUNK_S", "20")
    monkeypatch.setenv("ASR_WORKERS", "1")
    monkeypatch.chdir(tmp_path)
    return tmp_path
