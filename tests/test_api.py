# Copyright (c) 2026 The Frontier Company Limited. All rights reserved.
# Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE). Commercial use requires written permission from The Frontier Company Limited.
import time

from fastapi.testclient import TestClient

from asr_app.config import Settings
from asr_app.server import create_app


def _wait_done(client, job_id, timeout=30):
    for _ in range(timeout * 10):
        j = client.get(f"/api/jobs/{job_id}").json()
        if j["status"] in ("done", "error"):
            return j
        time.sleep(0.1)
    raise AssertionError("job did not finish")


def test_health_and_multi_upload(fake_env, wav_60s, wav_5s):
    app = create_app(Settings.from_env())
    with TestClient(app) as c:
        h = c.get("/api/health").json()
        assert h["ok"] and h["backend"] == "fake" and "th" in h["languages"]

        files = [("files", ("sixty.wav", wav_60s.read_bytes(), "audio/wav")),
                 ("files", ("five.wav", wav_5s.read_bytes(), "audio/wav"))]
        r = c.post("/api/jobs", files=files, data={"language": "th"})
        assert r.status_code == 200, r.text
        ids = [j["id"] for j in r.json()["jobs"]]
        assert len(ids) == 2

        done = [_wait_done(c, i) for i in ids]
        assert all(j["status"] == "done" for j in done), done
        sixty = next(j for j in done if j["filename"] == "sixty.wav")
        assert len(sixty["result"]["segments"]) >= 3          # chunked
        assert abs(sixty["result"]["duration"] - 60.0) < 0.5
        assert sixty["result"]["language"] == "th"

        srt = c.get(f"/api/jobs/{ids[0]}/download?format=srt")
        assert srt.status_code == 200 and "-->" in srt.text
        assert c.get(f"/api/jobs/{ids[0]}/download?format=nope").status_code == 400

        assert len(c.get("/api/jobs").json()["jobs"]) == 2
        assert c.delete(f"/api/jobs/{ids[0]}").status_code == 200
        assert c.get(f"/api/jobs/{ids[0]}").status_code == 404


def test_rejects_unknown_language_and_empty(fake_env, wav_5s):
    app = create_app(Settings.from_env())
    with TestClient(app) as c:
        r = c.post("/api/jobs", files=[("files", ("a.wav", wav_5s.read_bytes(), "audio/wav"))], data={"language": "xx"})
        assert r.status_code == 400
        r = c.post("/api/jobs", files=[("files", ("empty.wav", b"", "audio/wav"))], data={"language": "auto"})
        assert r.status_code == 400


def test_index_served(fake_env):
    app = create_app(Settings.from_env())
    with TestClient(app) as c:
        r = c.get("/")
        assert r.status_code == 200 and "Record from microphone" in r.text
