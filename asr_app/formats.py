# Copyright (c) 2026 The Frontier Company Limited. All rights reserved.
# Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE). Commercial use requires written permission from The Frontier Company Limited.
"""Output formats: txt, srt, vtt, json."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field


@dataclass
class Segment:
    start: float
    end: float
    text: str


@dataclass
class Transcript:
    text: str
    segments: list[Segment] = field(default_factory=list)
    language: str | None = None
    duration: float = 0.0
    model: str = ""
    file: str = ""

    def to_dict(self) -> dict:
        d = asdict(self)
        return d


def _ts(seconds: float, sep: str) -> str:
    seconds = max(0.0, seconds)
    h = int(seconds // 3600)
    m = int(seconds % 3600 // 60)
    s = int(seconds % 60)
    ms = int(round((seconds - int(seconds)) * 1000))
    if ms == 1000:
        s, ms = s + 1, 0
    return f"{h:02d}:{m:02d}:{s:02d}{sep}{ms:03d}"


def to_srt(t: Transcript) -> str:
    out = []
    for i, seg in enumerate(t.segments, 1):
        out.append(f"{i}\n{_ts(seg.start, ',')} --> {_ts(seg.end, ',')}\n{seg.text.strip()}\n")
    return "\n".join(out)


def to_vtt(t: Transcript) -> str:
    out = ["WEBVTT", ""]
    for seg in t.segments:
        out.append(f"{_ts(seg.start, '.')} --> {_ts(seg.end, '.')}\n{seg.text.strip()}\n")
    return "\n".join(out)


def to_txt(t: Transcript) -> str:
    return t.text.strip() + "\n"


def to_json(t: Transcript) -> str:
    return json.dumps(t.to_dict(), ensure_ascii=False, indent=2)


FORMATS = {"txt": (to_txt, "text/plain"), "srt": (to_srt, "application/x-subrip"),
           "vtt": (to_vtt, "text/vtt"), "json": (to_json, "application/json")}


def render(t: Transcript, fmt: str) -> tuple[str, str]:
    if fmt not in FORMATS:
        raise ValueError(f"unknown format {fmt}; choose from {', '.join(FORMATS)}")
    fn, mime = FORMATS[fmt]
    return fn(t), mime
