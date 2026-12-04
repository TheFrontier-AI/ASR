# Copyright (c) 2026 The Frontier Company Limited. All rights reserved.
# Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE). Commercial use requires written permission from The Frontier Company Limited.
"""ZIP in (a folder of recordings) and ZIP out (all transcripts of a batch)."""
from __future__ import annotations

import io
import json
import re
import zipfile
from pathlib import Path, PurePosixPath

from .formats import Transcript, render

MEDIA_EXT = {".mp3", ".wav", ".m4a", ".ogg", ".oga", ".opus", ".webm", ".mp4", ".mov", ".mkv", ".flac",
             ".aac", ".wma", ".amr", ".3gp", ".avi", ".mpeg", ".mpg", ".m4v", ".caf", ".aiff", ".aif"}


class ArchiveError(ValueError):
    pass


def is_media(name: str) -> bool:
    return Path(name).suffix.lower() in MEDIA_EXT


def safe_name(name: str, limit: int = 120) -> str:
    return re.sub(r"[^\w.\-]+", "_", name)[:limit] or "audio"


def media_members(zf: zipfile.ZipFile) -> list[zipfile.ZipInfo]:
    """Audio/video entries of a zip, skipping folders, macOS resource forks and hidden files."""
    out = []
    for info in zf.infolist():
        p = PurePosixPath(info.filename.replace("\\", "/"))
        if info.is_dir() or any(part.startswith(".") or part == "__MACOSX" for part in p.parts):
            continue
        if is_media(p.name):
            out.append(info)
    return out


def extract_media(zip_path: Path, dest: Path, max_files: int, max_total_bytes: int) -> list[tuple[str, Path, int]]:
    """Extract only the media files of `zip_path` into `dest` (flat, collision-free names).
    Returns (display name = path inside the zip, extracted path, size). Guards against
    path traversal (names are rebuilt, never joined as given) and zip bombs (size/count caps
    checked against the real bytes written, not the header)."""
    try:
        zf = zipfile.ZipFile(zip_path)
    except zipfile.BadZipFile as e:
        raise ArchiveError(f"{zip_path.name}: not a valid zip file") from e
    with zf:
        members = media_members(zf)
        if not members:
            raise ArchiveError(f"{zip_path.name}: no audio/video files inside")
        if len(members) > max_files:
            raise ArchiveError(f"{zip_path.name}: {len(members)} media files, limit is {max_files}")
        dest.mkdir(parents=True, exist_ok=True)
        total, out = 0, []
        for n, info in enumerate(members):
            display = info.filename.replace("\\", "/").lstrip("/")
            target = dest / f"{n:05d}_{safe_name(PurePosixPath(display).name)}"
            size = 0
            with zf.open(info) as src, open(target, "wb") as dst:
                while block := src.read(1 << 20):
                    size += len(block)
                    total += len(block)
                    if total > max_total_bytes:
                        dst.close()
                        target.unlink(missing_ok=True)
                        raise ArchiveError(f"{zip_path.name}: more than {max_total_bytes >> 20} MB uncompressed")
                    dst.write(block)
            if size:
                out.append((display, target, size))
            else:
                target.unlink(missing_ok=True)
        return out


def output_name(display: str, fmt: str, used: set[str]) -> str:
    """`folder/talk.mp3` -> `folder/talk.srt`, unique within one zip."""
    p = PurePosixPath(display)
    parts = [safe_name(x, 80) for x in p.parent.parts if x not in ("", ".", "..")]
    base = "/".join(parts + [safe_name(p.stem, 120)])
    name, k = f"{base}.{fmt}", 2
    while name in used:
        name, k = f"{base}_{k}.{fmt}", k + 1
    used.add(name)
    return name


def results_zip(items: list[tuple[str, Transcript | None, str | None]], formats: list[str]) -> bytes:
    """items: (display name, transcript or None, error or None) -> zip bytes with one file per
    transcript and format, plus _summary.json (status of every input) and _errors.txt if any failed."""
    buf, used = io.BytesIO(), set()
    summary, errors = [], []
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for display, t, err in items:
            row = {"file": display, "status": "done" if t else ("error" if err else "pending")}
            if t:
                row.update(language=t.language, duration=round(t.duration, 2), outputs=[])
                for fmt in formats:
                    name = output_name(display, fmt, used)
                    zf.writestr(name, render(t, fmt)[0])
                    row["outputs"].append(name)
            elif err:
                row["error"] = err
                errors.append(f"{display}\t{err}")
            summary.append(row)
        zf.writestr("_summary.json", json.dumps(summary, ensure_ascii=False, indent=2))
        if errors:
            zf.writestr("_errors.txt", "\n".join(errors) + "\n")
    return buf.getvalue()
