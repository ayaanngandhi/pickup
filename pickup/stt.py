"""Speech-to-text: Groq Whisper (REST) + a scripted stub for tests."""
from __future__ import annotations

from abc import ABC, abstractmethod
import logging

import numpy as np
import requests

from .audio import to_wav_bytes
from .keys import KeyRing, classify_key_error, mask_key, provider_for_env

log = logging.getLogger("pickup.stt")


class SttError(RuntimeError):
    pass


class Stt(ABC):
    @abstractmethod
    def transcribe(self, samples: np.ndarray, rate: int) -> str: ...


class GroqStt(Stt):
    URL = "https://api.groq.com/openai/v1/audio/transcriptions"

    def __init__(self, api_key: str, model: str = "whisper-large-v3-turbo",
                 language: str = "en", prompt: str = "", timeout: float = 45.0,
                 key_ring: KeyRing | None = None,
                 key_provider: str = "groq",
                 api_key_env: str = "GROQ_API_KEY"):
        self.key_ring = key_ring
        self.api_key_env = (api_key_env or "GROQ_API_KEY").strip()
        self.key_provider = (key_provider or provider_for_env(self.api_key_env) or "groq").strip() if key_ring is not None else ""
        resolved_key = api_key
        if not resolved_key and self.key_ring is not None and self.key_provider:
            resolved_key = self.key_ring.next_key(self.key_provider, extra_env=self.api_key_env) or ""
        if not resolved_key:
            raise SttError("missing Groq API key (set GROQ_API_KEY or stt.api_key_env)")
        self.api_key = resolved_key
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
        wav_bytes = to_wav_bytes(samples, rate)
        initial_model = self.model
        tried_keys: set[str] = set()

        while True:
            if self.key_ring is not None and self.key_provider:
                if (
                    not self.api_key
                    or self.api_key in tried_keys
                    or self.key_ring.is_invalid(self.key_provider, self.api_key)[0]
                    or self.key_ring.is_exhausted(self.key_provider, self.api_key)[0]
                ):
                    next_k = self.key_ring.next_key(
                        self.key_provider, exclude=tried_keys, extra_env=self.api_key_env
                    )
                    if next_k is None:
                        raise SttError(f"no healthy API keys available for {self.key_provider}")
                    self.api_key = next_k
                tried_keys.add(self.api_key)

            files = {"file": ("audio.wav", wav_bytes, "audio/wav")}
            try:
                r = requests.post(self.URL, headers={"Authorization": f"Bearer {self.api_key}"},
                                  files=files, data=data, timeout=self.timeout)
            except requests.RequestException as exc:
                raise SttError(f"groq request failed: {exc}") from exc
            if r.status_code != 200:
                err_msg = f"groq {r.status_code}: {r.text[:300]}"
                if self.key_ring is not None and self.key_provider:
                    kind = classify_key_error(r.text, status_code=r.status_code)
                    if kind == "quota":
                        self.key_ring.mark_exhausted(self.key_provider, self.api_key, err_msg)
                    elif kind == "auth":
                        self.key_ring.mark_invalid(self.key_provider, self.api_key, err_msg)
                    if kind:
                        next_k = self.key_ring.next_key(
                            self.key_provider, exclude=tried_keys, extra_env=self.api_key_env
                        )
                        if next_k is not None:
                            assert self.model == initial_model
                            log.warning(
                                "STT (%s) key %s failed (%s); rotating to %s (model unchanged: %s)",
                                self.key_provider,
                                mask_key(self.api_key),
                                kind,
                                mask_key(next_k),
                                self.model,
                            )
                            self.api_key = next_k
                            continue
                raise SttError(err_msg)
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
