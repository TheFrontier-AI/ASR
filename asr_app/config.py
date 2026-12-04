# Copyright (c) 2026 The Frontier Company Limited. All rights reserved.
# Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE). Commercial use requires written permission from The Frontier Company Limited.
"""Settings, all from environment variables (see .env.example)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _load_dotenv(path: Path = Path(".env")) -> None:
    """Minimal .env loader (no dependency): KEY=VALUE lines, no override of real env."""
    if not path.is_file():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, _, v = line.partition("=")
        k, v = k.strip(), v.split(" #", 1)[0].strip().strip('"').strip("'")
        os.environ.setdefault(k, v)


@dataclass
class Settings:
    backend: str = "vllm"
    vllm_base_url: str = "http://127.0.0.1:8100/v1"
    vllm_model: str = "openai/whisper-large-v3-turbo"
    vllm_api_key: str = ""
    vllm_use_prompt: bool = False
    mlx_model: str = "mlx-community/whisper-large-v3-turbo"
    whisper_model: str = "turbo"
    host: str = "0.0.0.0"
    port: int = 8200
    workers: int = 4
    concurrency: int = 16
    retries: int = 3
    chunk_s: float = 20.0
    data_dir: Path = field(default_factory=lambda: Path("./data"))
    max_upload_mb: int = 500
    ssl_cert: str = ""
    ssl_key: str = ""
    api_keys: tuple[str, ...] = ()
    cors_origins: tuple[str, ...] = ("*",)
    max_zip_mb: int = 4096
    max_zip_files: int = 5000
    keep_jobs: int = 5000

    @classmethod
    def from_env(cls) -> "Settings":
        _load_dotenv()
        e = os.environ.get
        return cls(
            backend=e("ASR_BACKEND", "vllm").lower(),
            vllm_base_url=e("VLLM_BASE_URL", "http://127.0.0.1:8100/v1").rstrip("/"),
            vllm_model=e("VLLM_MODEL", "openai/whisper-large-v3-turbo"),
            vllm_api_key=e("VLLM_API_KEY", ""),
            vllm_use_prompt=e("VLLM_USE_PROMPT", "0") in ("1", "true", "yes"),
            mlx_model=e("MLX_MODEL", "mlx-community/whisper-large-v3-turbo"),
            whisper_model=e("WHISPER_MODEL", "turbo"),
            host=e("ASR_HOST", "0.0.0.0"),
            port=int(e("ASR_PORT", "8200")),
            workers=max(1, int(e("ASR_WORKERS", "4"))),
            concurrency=max(1, int(e("ASR_CONCURRENCY", "16"))),
            retries=max(0, int(e("ASR_RETRIES", "3"))),
            chunk_s=float(e("ASR_CHUNK_S", "20")),
            data_dir=Path(e("ASR_DATA_DIR", "./data")),
            max_upload_mb=int(e("ASR_MAX_UPLOAD_MB", "500")),
            ssl_cert=e("ASR_SSL_CERT", ""),
            ssl_key=e("ASR_SSL_KEY", ""),
            api_keys=tuple(k.strip() for k in e("ASR_API_KEYS", "").split(",") if k.strip()),
            cors_origins=tuple(o.strip() for o in e("ASR_CORS_ORIGINS", "*").split(",") if o.strip()),
            max_zip_mb=int(e("ASR_MAX_ZIP_MB", "4096")),
            max_zip_files=int(e("ASR_MAX_ZIP_FILES", "5000")),
            keep_jobs=max(10, int(e("ASR_KEEP_JOBS", "5000"))),
        )

    def model_name(self) -> str:
        return {"vllm": self.vllm_model, "mlx": self.mlx_model,
                "whisper": self.whisper_model}.get(self.backend, "fake")
