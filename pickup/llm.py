"""The brain: any OpenAI-compatible chat-completions endpoint, with short
conversation memory. Plus an EchoLlM stub for tests."""
from __future__ import annotations

import logging
import os
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import requests

from .keys import KeyRing, classify_key_error, mask_key, provider_for_env

log = logging.getLogger("pickup.llm")


class LlmError(RuntimeError):
    pass


@dataclass(frozen=True)
class BrainSpec:
    id: str
    label: str
    backend: str
    base_url: str
    model: str
    api_key_env: str
    session_id: str = ""
    model_options: dict[str, Any] | None = None
    extra_body: dict[str, Any] | None = None
    wired: bool = True
    notes: str = ""


BRAIN_SPECS: dict[str, BrainSpec] = {
    "gemini_live_1": BrainSpec(
        id="gemini_live_1",
        label="Gemini Live 1",
        backend="gemini_live_1",
        base_url="",
        model="gemini-live-1",
        api_key_env="GEMINI_API_KEY",
        wired=True,
        notes="Primary provider: Google Gemini Live API (BidiGenerateContent S2S, models/gemini-live-1).",
    ),
    "gemini_live_duplex_1": BrainSpec(
        id="gemini_live_duplex_1",
        label="Gemini Live Duplex 1",
        backend="gemini_live_duplex_1",
        base_url="",
        model="gemini-live-duplex-1",
        api_key_env="GEMINI_API_KEY",
        wired=True,
        notes="Primary provider: Google Live Interactions API full-duplex S2S (gemini-live-duplex-1).",
    ),
    "hermes": BrainSpec(
        id="hermes",
        label="OpenAI-Compatible / Hermes",
        backend="openai_compat",
        base_url="http://127.0.0.1:8642/v1",
        model="default",
        api_key_env="HERMES_API_SERVER_KEY",
        session_id="",
        model_options={"reasoning": {"enabled": False}},
        wired=True,
        notes="Example OpenAI-compatible gateway preset (configure base_url/model in config.toml).",
    ),
    "nvidia": BrainSpec(
        id="nvidia",
        label="Nemotron 3.5 Lightning (NVIDIA NIM)",
        backend="nvidia",
        base_url="https://integrate.api.nvidia.com/v1",
        model="nvidia/nemotron-3.5-lightning-30b-a3b",
        api_key_env="NVIDIA_API_KEY",
        session_id="",
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        wired=True,
        notes="Example hosted OpenAI-compatible endpoint (NVIDIA NIM).",
    ),
}

NVIDIA_DEFAULT_BASE_URL = "https://integrate.api.nvidia.com/v1"
NVIDIA_DEFAULT_MODEL = "nvidia/nemotron-3.5-lightning-30b-a3b"
NVIDIA_DEFAULT_API_KEY_ENV = "NVIDIA_API_KEY"


def active_brain_id(cfg_llm: Any) -> str:
    """Identify which brain preset matches the current LlmConfig."""
    backend = getattr(cfg_llm, "backend", "openai_compat")
    if backend in BRAIN_SPECS:
        return backend
    base_url = (getattr(cfg_llm, "base_url", "") or "").lower()
    if "integrate.api.nvidia.com" in base_url:
        return "nvidia"
    if backend == "openai_compat":
        return "hermes"
    return backend


def brain_availability(spec: BrainSpec) -> tuple[bool, str]:
    if spec.api_key_env:
        provider = provider_for_env(spec.api_key_env)
        avail, reason = KeyRing().availability(provider, extra_env=spec.api_key_env)
        if not spec.wired:
            return False, (f"{reason} / not wired yet" if not avail else "not wired yet")
        return avail, reason
    if not spec.wired:
        return False, "not wired yet"
    return True, "ready"


class Llm(ABC):
    @abstractmethod
    def reply(self, text: str) -> str: ...

    def reset(self) -> None:
        return None


class ChatLlm(Llm):
    def __init__(self, base_url: str, api_key: str, model: str, system: str = "",
                 temperature: float = 0.4, max_history: int = 16, timeout: float = 60.0,
                 headers: dict[str, str] | None = None, session_id: str = "",
                 model_options: dict | None = None, extra_body: dict | None = None,
                 allow_empty_key: bool = False,
                 key_ring: KeyRing | None = None,
                 key_provider: str = "",
                 api_key_env: str = ""):
        self.key_ring = key_ring
        self.api_key_env = (api_key_env or "").strip()
        self.key_provider = (key_provider or provider_for_env(self.api_key_env)).strip() if key_ring is not None else ""
        resolved_key = api_key
        if not resolved_key and self.key_ring is not None and self.key_provider:
            resolved_key = self.key_ring.next_key(self.key_provider, extra_env=self.api_key_env) or ""
        if not resolved_key and not allow_empty_key:
            raise LlmError("missing LLM API key (set the env var named by llm.api_key_env)")
        self.base_url = base_url.rstrip("/")
        self.api_key = resolved_key
        self.model = model
        self.system = system
        self.temperature = temperature
        self.max_history = max_history
        self.timeout = timeout
        self.extra_headers = dict(headers or {})
        self.session_id = (session_id or "").strip()
        self.model_options = dict(model_options or {})
        self.extra_body = dict(extra_body or {})
        self.messages: list[dict[str, str]] = []

    def _headers(self) -> dict[str, str]:
        h = {"Content-Type": "application/json"}
        if self.api_key:
            h["Authorization"] = f"Bearer {self.api_key}"
        h.update(self.extra_headers)
        if self.session_id:
            h["X-Hermes-Session-Id"] = self.session_id
        return h

    def _url(self) -> str:
        if self.base_url.endswith("/chat/completions"):
            return self.base_url
        return self.base_url + "/chat/completions"

    def _window(self, extra: dict[str, str] | None = None) -> list[dict[str, str]]:
        msgs = ([{"role": "system", "content": self.system}] if self.system else [])
        history = self.messages + ([extra] if extra is not None else [])
        tail = history[-self.max_history:] if self.max_history else history
        return msgs + tail

    def reply(self, text: str) -> str:
        user_msg = {"role": "user", "content": text}
        if self.session_id:
            # Hermes loads session history from state.db; send only ephemeral system + current turn.
            messages = ([{"role": "system", "content": self.system}] if self.system else []) + [user_msg]
        else:
            messages = self._window(user_msg)
        payload: dict = {"model": self.model, "messages": messages, "temperature": self.temperature}
        if self.model_options:
            payload["model_options"] = self.model_options
        if self.extra_body:
            payload.update(self.extra_body)

        initial_model = self.model
        initial_base_url = self.base_url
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
                        raise LlmError(f"no healthy API keys available for {self.key_provider}")
                    self.api_key = next_k
                tried_keys.add(self.api_key)

            try:
                r = requests.post(self._url(), headers=self._headers(),
                                  json=payload, timeout=self.timeout)
            except requests.RequestException as exc:
                raise LlmError(f"llm request failed: {exc}") from exc

            if r.status_code != 200:
                err_msg = f"llm {r.status_code}: {r.text[:300]}"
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
                            assert self.model == initial_model and self.base_url == initial_base_url
                            log.warning(
                                "LLM (%s) key %s failed (%s); rotating to %s (model unchanged: %s)",
                                self.key_provider,
                                mask_key(self.api_key),
                                kind,
                                mask_key(next_k),
                                self.model,
                            )
                            self.api_key = next_k
                            continue
                raise LlmError(err_msg)
            break

        try:
            content = r.json()["choices"][0]["message"]["content"]
        except (KeyError, IndexError, ValueError, TypeError) as exc:
            raise LlmError(f"unexpected llm response: {r.text[:300]}") from exc
        if content is None:
            raise LlmError(f"empty llm response content: {r.text[:300]}")
        content = str(content).strip()
        if not self.session_id:
            self.messages.append(user_msg)
            self.messages.append({"role": "assistant", "content": content})
        return content

    def reset(self) -> None:
        self.messages = []


class EchoLlm(Llm):
    def __init__(self) -> None:
        self.seen: list[str] = []

    def reply(self, text: str) -> str:
        self.seen.append(text)
        return f"Got it: {text}"
