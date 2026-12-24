"""Speech-to-text: Groq Whisper (REST) + a scripted stub for tests."""
from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import requests

from .audio import to_wav_bytes


class SttError(RuntimeError):
    pass


class Stt(ABC):
    @abstractmethod
    def transcribe(self, samples: np.ndarray, rate: int) -> str: ...


class GroqStt(Stt):
    URL = "https://api.groq.com/openai/v1/audio/transcriptions"

    def __init__(self, api_key: str, model: str = "whisper-large-v3-turbo",
                 language: str = "en", prompt: str = "", timeout: float = 45.0):
        if not api_key:
            raise SttError("missing Groq API key (set GROQ_API_KEY or stt.api_key_env)")
        self.api_key = api_key
        self.model = model
        self.language = language
        self.prompt = prompt
        self.timeout = timeout

    def transcribe(self, samples: np.ndarray, rate: int) -> str:
        data = {"model": self.model, "response_format": "json"}
        if self.language:
            data["language"] = self.language
        if self.prompt:
            data["prompt"] = self.prompt
        files = {"file": ("audio.wav", to_wav_bytes(samples, rate), "audio/wav")}
        try:
            r = requests.post(self.URL, headers={"Authorization": f"Bearer {self.api_key}"},
                              files=files, data=data, timeout=self.timeout)
        except requests.RequestException as exc:
            raise SttError(f"groq request failed: {exc}") from exc
        if r.status_code != 200:
            raise SttError(f"groq {r.status_code}: {r.text[:300]}")
        return str(r.json().get("text", "")).strip()


class ScriptedStt(Stt):
    """Returns pre-written lines in order (for tests / demos)."""

    def __init__(self, lines: list[str]):
        self._lines = list(lines)
        self.calls = 0

    def transcribe(self, samples: np.ndarray, rate: int) -> str:
        self.calls += 1
        if not self._lines:
            return ""
        return self._lines.pop(0)
