# Copyright (c) 2026 The Frontier Company Limited. All rights reserved.
# Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE). Commercial use requires written permission from The Frontier Company Limited.
import numpy as np

from asr_app.audio import SR, plan_chunks, read_wav, slice_chunk, write_wav
from tests.conftest import tone_with_gaps


def test_chunks_cover_whole_signal_and_cut_in_silence():
    y = tone_with_gaps(60.0, gap_every_s=7.0, gap_s=0.4)
    chunks = plan_chunks(y, target_s=20.0, search_s=8.0)
    assert chunks[0].start_s == 0.0
    assert abs(chunks[-1].end_s - 60.0) < 1e-6
    for a, b in zip(chunks, chunks[1:]):
        assert a.end_s == b.start_s
        assert 8.0 <= a.duration <= 20.5
        # the cut must land inside a silent gap (gap at 7,14,21,... s each 0.4 s long)
        pos = a.end_s % 7.0
        assert pos < 0.5 or pos > 6.9, f"cut at {a.end_s:.2f}s is not in a gap"
    assert len(chunks) >= 3


def test_short_signal_is_one_chunk():
    y = tone_with_gaps(5.0)
    assert len(plan_chunks(y, target_s=20.0)) == 1


def test_zero_target_disables_chunking():
    y = tone_with_gaps(90.0)
    assert len(plan_chunks(y, target_s=0)) == 1


def test_wav_roundtrip(tmp_path):
    y = tone_with_gaps(2.0)
    p = write_wav(y, tmp_path / "a.wav")
    back = read_wav(p)
    assert len(back) == len(y)
    assert np.max(np.abs(back - y)) < 1e-3
    c = plan_chunks(y, target_s=20)[0]
    assert len(slice_chunk(y, c)) == len(y)
    assert SR == 16000
