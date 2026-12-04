# Copyright (c) 2026 The Frontier Company Limited. All rights reserved.
# Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE). Commercial use requires written permission from The Frontier Company Limited.
"""OpenAI-compatible /v1/audio/transcriptions client (vLLM, or any server with that API)."""
from __future__ import annotations

from pathlib import Path

import httpx

from ..formats import Segment, Transcript
from .base import Backend, BackendError


class VLLMBackend(Backend):
    name = "vllm"
    supports_prompt = False

    def __init__(self, base_url: str, model: str, api_key: str = "", timeout_s: float = 600.0,
                 max_connections: int = 32):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self.client = httpx.Client(timeout=httpx.Timeout(timeout_s, connect=10.0),
                                   limits=httpx.Limits(max_connections=max_connections,
                                                       max_keepalive_connections=max_connections))

    def health(self) -> dict:
        try:
            r = self.client.get(f"{self.base_url}/models", headers=self.headers, timeout=5.0)
            r.raise_for_status()
            ids = [m.get("id") for m in r.json().get("data", [])]
            return {"backend": self.name, "model": self.model, "ok": self.model in ids or not ids,
                    "served_models": ids, "url": self.base_url}
        except Exception as e:  # noqa: BLE001
            return {"backend": self.name, "model": self.model, "ok": False, "error": str(e), "url": self.base_url}

    def _post(self, wav_path: Path, data: dict) -> httpx.Response:
        with open(wav_path, "rb") as f:
            files = {"file": (wav_path.name, f, "audio/wav")}
            return self.client.post(f"{self.base_url}/audio/transcriptions", data=data,
                                    files=files, headers=self.headers)

    def transcribe(self, wav_path: Path, language=None, prompt=None) -> Transcript:
        data = {"model": self.model, "response_format": "verbose_json", "temperature": "0"}
        if language and language != "auto":
            data["language"] = language
        if prompt and self.supports_prompt:
            data["prompt"] = prompt
        try:
            r = self._post(wav_path, data)
            if r.status_code != 200:
                # verbose_json can fail inside vLLM's segment builder (IndexError, 500) and is
                # rejected by some servers (400); plain json always works, we just lose segments.
                data["response_format"] = "json"
                r = self._post(wav_path, data)
            if r.status_code != 200:
                raise BackendError(f"{r.status_code} from {self.base_url}: {r.text[:300]}",
                                   retryable=r.status_code == 429 or r.status_code >= 500)
            body = r.json()
        except httpx.HTTPError as e:
            raise BackendError(f"cannot reach {self.base_url}: {e}", retryable=True) from e
        text = (body.get("text") or "").strip()
        segs = [Segment(float(s.get("start", 0)), float(s.get("end", 0)), s.get("text", ""))
                for s in body.get("segments") or []]
        return Transcript(text=text, segments=segs, language=body.get("language") or language,
                          duration=float(body.get("duration") or 0.0), model=self.model)
