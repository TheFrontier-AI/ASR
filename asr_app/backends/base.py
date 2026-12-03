from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

from ..formats import Transcript


class BackendError(RuntimeError):
    pass


class Backend(ABC):
    name = "base"
    model = ""
    #: True when the backend returns usable segment timestamps for long audio on its own,
    #: so the pipeline may send the whole file instead of chunking.
    native_long_audio = False
    #: Whether to pass the previous chunk's text as the Whisper prompt. vLLM's Whisper prompt
    #: handling degrades output badly (repeated tokens, dropped text), so it is off there.
    supports_prompt = True

    @abstractmethod
    def transcribe(self, wav_path: Path, language: str | None = None,
                   prompt: str | None = None) -> Transcript: ...

    def health(self) -> dict:
        return {"backend": self.name, "model": self.model, "ok": True}
