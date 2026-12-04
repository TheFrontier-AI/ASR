# Copyright (c) 2026 The Frontier Company Limited. All rights reserved.
# Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE). Commercial use requires written permission from The Frontier Company Limited.
import io
import json
import threading
import time
import zipfile
from pathlib import Path

from fastapi.testclient import TestClient

from asr_app.backends.base import Backend, BackendError, LimitedBackend
from asr_app.cli import main as cli_main
from asr_app.config import Settings
from asr_app.formats import Segment, Transcript
from asr_app.server import create_app
from asr_app.transcribe import transcribe_file


def _zip(entries: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name, data in entries.items():
            zf.writestr(name, data)
    return buf.getvalue()


def _wait_batch(c, bid, timeout=30):
    for _ in range(timeout * 10):
        b = c.get(f"/api/batches/{bid}").json()
        if b["complete"]:
            return b
        time.sleep(0.1)
    raise AssertionError("batch did not finish")


def test_zip_upload_becomes_batch_and_zip_download(fake_env, wav_60s, wav_5s):
    data = _zip({"calls/a.wav": wav_60s.read_bytes(), "calls/sub/b.wav": wav_5s.read_bytes(),
                 "__MACOSX/calls/._a.wav": b"junk", "notes.txt": b"not audio", ".hidden.wav": b"x"})
    with TestClient(create_app(Settings.from_env())) as c:
        r = c.post("/api/jobs", files=[("files", ("calls.zip", data, "application/zip"))], data={"language": "th"})
        assert r.status_code == 200, r.text
        body = r.json()
        assert len(body["jobs"]) == 2
        names = sorted(j["filename"] for j in body["jobs"])
        assert names == ["calls/a.wav", "calls/sub/b.wav"]
        b = _wait_batch(c, body["batch"]["id"])
        assert b["done"] == 2 and b["error"] == 0 and b["total"] == 2

        z = c.get(f"/api/batches/{b['id']}/download?formats=txt,srt")
        assert z.status_code == 200 and z.headers["content-type"] == "application/zip"
        zf = zipfile.ZipFile(io.BytesIO(z.content))
        got = set(zf.namelist())
        assert {"calls/a.txt", "calls/a.srt", "calls/sub/b.txt", "_summary.json"} <= got
        summary = json.loads(zf.read("_summary.json"))
        assert all(row["status"] == "done" for row in summary)

        assert c.get("/api/download?formats=txt").status_code == 200
        assert c.get(f"/api/batches/{b['id']}/download?formats=pdf").status_code == 400
        assert c.delete(f"/api/batches/{b['id']}").status_code == 200
        assert c.get("/api/jobs").json()["jobs"] == []


def test_bad_zip_rejected(fake_env):
    with TestClient(create_app(Settings.from_env())) as c:
        r = c.post("/api/jobs", files=[("files", ("x.zip", b"not a zip", "application/zip"))])
        assert r.status_code == 400 and "zip" in r.text
        r = c.post("/api/jobs", files=[("files", ("y.zip", _zip({"readme.txt": b"hi"}), "application/zip"))])
        assert r.status_code == 400 and "no audio" in r.text


def test_openai_compatible_endpoint(fake_env, wav_60s):
    with TestClient(create_app(Settings.from_env())) as c:
        assert c.get("/v1/models").json()["data"][0]["id"] == "fake"
        f = {"file": ("talk.wav", wav_60s.read_bytes(), "audio/wav")}
        r = c.post("/v1/audio/transcriptions", files=f, data={"model": "x", "language": "th"})
        assert r.status_code == 200 and "fake transcript" in r.json()["text"]
        r = c.post("/v1/audio/transcriptions", files=f, data={"response_format": "verbose_json"})
        v = r.json()
        assert abs(v["duration"] - 60) < 0.5 and len(v["segments"]) >= 3
        assert [s["start"] for s in v["segments"]] == sorted(s["start"] for s in v["segments"])
        r = c.post("/v1/audio/transcriptions", files=f, data={"response_format": "srt"})
        assert "-->" in r.text
        assert c.post("/v1/audio/transcriptions", files=f, data={"response_format": "mp3"}).status_code == 400


def test_api_keys(fake_env, monkeypatch, wav_5s):
    monkeypatch.setenv("ASR_API_KEYS", "k1,k2")
    with TestClient(create_app(Settings.from_env())) as c:
        assert c.get("/api/health").json()["auth_required"] is True     # health stays open
        assert c.get("/api/jobs").status_code == 401
        assert c.get("/v1/models").status_code == 401
        assert c.get("/api/jobs", headers={"Authorization": "Bearer k2"}).status_code == 200
        assert c.get("/api/jobs", headers={"X-API-Key": "k1"}).status_code == 200
        assert c.get("/api/jobs?key=k1").status_code == 200
        assert c.get("/api/jobs", headers={"Authorization": "Bearer nope"}).status_code == 401
        assert c.get("/").status_code == 200                            # UI page itself is public


class SlowBackend(Backend):
    """Records the peak number of concurrent calls; chunk text = its start offset in samples."""
    name, model, supports_prompt = "slow", "slow", False

    def __init__(self):
        self.now = self.peak = 0
        self.lock = threading.Lock()

    def transcribe(self, wav_path: Path, language=None, prompt=None) -> Transcript:
        with self.lock:
            self.now += 1
            self.peak = max(self.peak, self.now)
        time.sleep(0.05)
        with self.lock:
            self.now -= 1
        return Transcript(text=wav_path.stem, segments=[Segment(0, 1, wav_path.stem)], language="th")


def test_parallel_chunks_keep_order_and_respect_limit(wav_60s):
    inner = SlowBackend()
    b = LimitedBackend(inner, concurrency=2)
    t = transcribe_file(wav_60s, b, None, chunk_s=5.0, parallel=8)
    words = t.text.split()
    assert words == sorted(words) and len(words) >= 8          # chunk_0000 chunk_0001 ... in order
    assert inner.peak == 2                                      # never above the global limit
    assert t.language == "th"


class FlakyBackend(Backend):
    name, model, supports_prompt = "flaky", "flaky", False

    def __init__(self, fail_times, retryable=True):
        self.left, self.retryable, self.calls = fail_times, retryable, 0

    def transcribe(self, wav_path, language=None, prompt=None):
        self.calls += 1
        if self.left > 0:
            self.left -= 1
            raise BackendError("503 busy", retryable=self.retryable)
        return Transcript(text="ok")


def test_retries_transient_errors_only(wav_5s, monkeypatch):
    monkeypatch.setattr("asr_app.backends.base.time.sleep", lambda s: None)
    b = LimitedBackend(FlakyBackend(2), retries=3)
    assert b.transcribe(wav_5s).text == "ok" and b.retried == 2
    b = LimitedBackend(FlakyBackend(1, retryable=False), retries=3)
    try:
        b.transcribe(wav_5s)
        raise AssertionError("should have raised")
    except BackendError:
        assert b.inner.calls == 1


def test_cli_batch_resumes(fake_env, wav_60s, wav_5s, tmp_path):
    src = tmp_path / "in"
    (src / "day1").mkdir(parents=True)
    (src / "day1" / "a.wav").write_bytes(wav_60s.read_bytes())
    (src / "b.wav").write_bytes(wav_5s.read_bytes())
    z = tmp_path / "more.zip"
    z.write_bytes(_zip({"c.wav": wav_5s.read_bytes()}))
    out = tmp_path / "out"
    assert cli_main(["batch", str(src), str(z), "-o", str(out), "-f", "txt", "srt", "-c", "4"]) == 0
    m = json.loads((out / "_batch.json").read_text())["files"]
    assert set(m) == {"day1/a.wav", "b.wav", "more/c.wav"} and all(v["status"] == "done" for v in m.values())
    assert (out / "day1" / "a.srt").is_file() and (out / "more" / "c.txt").is_file()
    before = (out / "b.txt").stat().st_mtime_ns
    (out / "day1" / "a.srt").unlink()                     # lost output -> redone; others skipped
    assert cli_main(["batch", str(src), str(z), "-o", str(out), "-f", "txt", "srt"]) == 0
    assert (out / "day1" / "a.srt").is_file() and (out / "b.txt").stat().st_mtime_ns == before
