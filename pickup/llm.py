"""The brain: any OpenAI-compatible chat-completions endpoint, with short
conversation memory. Plus an EchoLlM stub for tests."""
from __future__ import annotations

from abc import ABC, abstractmethod

import requests


class LlmError(RuntimeError):
    pass


class Llm(ABC):
    @abstractmethod
    def reply(self, text: str) -> str: ...

    def reset(self) -> None:
        return None


class ChatLlm(Llm):
    def __init__(self, base_url: str, api_key: str, model: str, system: str = "",
                 temperature: float = 0.4, max_history: int = 16, timeout: float = 60.0,
                 headers: dict[str, str] | None = None):
        if not api_key:
            raise LlmError("missing LLM API key (set the env var named by llm.api_key_env)")
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.system = system
        self.temperature = temperature
        self.max_history = max_history
        self.timeout = timeout
        self.extra_headers = dict(headers or {})
        self.messages: list[dict[str, str]] = []

    def _headers(self) -> dict[str, str]:
        h = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        h.update(self.extra_headers)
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
        payload = {"model": self.model, "messages": self._window(user_msg), "temperature": self.temperature}
        try:
            r = requests.post(self._url(), headers=self._headers(),
                              json=payload, timeout=self.timeout)
        except requests.RequestException as exc:
            raise LlmError(f"llm request failed: {exc}") from exc
        if r.status_code != 200:
            raise LlmError(f"llm {r.status_code}: {r.text[:300]}")
        try:
            content = r.json()["choices"][0]["message"]["content"]
        except (KeyError, IndexError, ValueError, TypeError) as exc:
            raise LlmError(f"unexpected llm response: {r.text[:300]}") from exc
        if content is None:
            raise LlmError(f"empty llm response content: {r.text[:300]}")
        content = str(content).strip()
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
