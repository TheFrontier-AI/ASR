# Copyright (c) 2026 The Frontier Company Limited. All rights reserved.
# Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE). Commercial use requires written permission from The Frontier Company Limited.
from asr_app.formats import Segment, Transcript, render, to_srt, to_vtt


def _t():
    return Transcript(text="สวัสดี ครับ hello", language="th", duration=3.7,
                      segments=[Segment(0.0, 1.25, "สวัสดี ครับ"), Segment(1.25, 3.7, " hello")])


def test_srt():
    s = to_srt(_t())
    assert "1\n00:00:00,000 --> 00:00:01,250\nสวัสดี ครับ" in s
    assert "2\n00:00:01,250 --> 00:00:03,700\nhello" in s


def test_vtt():
    v = to_vtt(_t())
    assert v.startswith("WEBVTT")
    assert "00:00:01.250 --> 00:00:03.700" in v


def test_render_json_and_unknown():
    body, mime = render(_t(), "json")
    assert mime == "application/json" and '"language": "th"' in body
    try:
        render(_t(), "docx")
    except ValueError as e:
        assert "unknown format" in str(e)
    else:
        raise AssertionError("expected ValueError")


def test_long_timestamp_rolls_hours():
    t = Transcript(text="x", segments=[Segment(3661.999, 3662.0, "x")])
    assert to_srt(t).startswith("1\n01:01:01,999 --> 01:01:02,000")
