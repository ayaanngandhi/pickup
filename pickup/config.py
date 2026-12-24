"""Configuration: dataclasses, a TOML file, and PICKUP_* environment overrides.

Search order for the TOML file:
  1. $PICKUP_CONFIG
  2. ./pickup.toml
  3. ~/.config/pickup/config.toml

Secrets are never stored in the TOML file. They are read from the environment
(optionally seeded from ~/.config/pickup/env, KEY=VALUE lines, 0600) and named
by each section's ``api_key_env`` field.
"""
from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, TypeVar

ENV_FILE = Path.home() / ".config" / "pickup" / "env"


@dataclass
class AudioConfig:
    backend: str = "blackhole"  # blackhole | file | null
    input_device: str = "BlackHole 2ch"
    output_device: str = "BlackHole 2ch"
    in_rate: int = 16000
    out_rate: int = 24000
    block_ms: int = 30
    hw_rate: int = 48000  # device stream rate (BlackHole native); resampled in software
    route_system_default: bool = True  # macOS: point system default in/out at the device during a call


@dataclass
class VadConfig:
    energy: float = 0.004
    speech_start_blocks: int = 3
    silence_s: float = 0.8
    min_speech_s: float = 0.25
    max_utterance_s: float = 30.0


@dataclass
class SttConfig:
    backend: str = "groq"  # groq | scripted
    api_key_env: str = "GROQ_API_KEY"
    model: str = "whisper-large-v3-turbo"
    language: str = "en"
    prompt: str = ""


@dataclass
class LlmConfig:
    backend: str = "openai_compat"  # openai_compat | echo
    base_url: str = "https://opencode.ai/zen/go/v1"
    model: str = "deepseek-v4.1-flash"
    api_key_env: str = "OPENCODE_GO_API_KEY"
    system: str = (
        "You are Toby, an AI assistant on a live phone call on behalf of Ayaan. "
        "Keep replies to one or two short, natural spoken sentences. If you did not "
        "catch something, ask briefly. Never mention that you are reading text."
    )
    temperature: float = 0.4
    max_history: int = 16
    # Extra request headers (some gateways want a session id or browser User-Agent).
    headers: dict[str, str] = field(default_factory=dict)


@dataclass
class TtsConfig:
    backend: str = "edge"  # edge | silent
    voice: str = "en-IN-NeerjaNeural"
    rate: str = "+0%"


@dataclass
class CallConfig:
    greeting: str = "Hello, this is Toby, an AI assistant calling on behalf of Ayaan."
    max_seconds: float = 240.0
    idle_hangup_s: float = 15.0
    listen_timeout_s: float = 20.0
    answer_timeout_s: float = 45.0


@dataclass
class IncomingConfig:
    poll_s: float = 1.0
    notify: bool = True
    hermes_url: str = "http://192.168.68.129:8642/v1/chat/completions"
    hermes_model: str = "ayaan"
    api_key_env: str = "HERMES_API_SERVER_KEY"
    prompt: str = ("[pickup] Incoming call ringing on the Mac (caller: {caller}, "
                   "from the Phone.app accessibility state). Tell Ayaan.")


@dataclass
class Config:
    audio: AudioConfig = field(default_factory=AudioConfig)
    vad: VadConfig = field(default_factory=VadConfig)
    stt: SttConfig = field(default_factory=SttConfig)
    llm: LlmConfig = field(default_factory=LlmConfig)
    tts: TtsConfig = field(default_factory=TtsConfig)
    call: CallConfig = field(default_factory=CallConfig)
    incoming: IncomingConfig = field(default_factory=IncomingConfig)


_SECTIONS: dict[str, type] = {
    "audio": AudioConfig,
    "vad": VadConfig,
    "stt": SttConfig,
    "llm": LlmConfig,
    "tts": TtsConfig,
    "call": CallConfig,
    "incoming": IncomingConfig,
}

T = TypeVar("T")


def _coerce(old: Any, raw: str) -> Any:
    if isinstance(old, bool):
        return raw.strip().lower() in ("1", "true", "yes", "on")
    if isinstance(old, int):
        return int(raw)
    if isinstance(old, float):
        return float(raw)
    return raw


def _apply_section(dc: Any, values: dict[str, Any]) -> None:
    names = {f.name for f in fields(dc)}
    for key, value in values.items():
        if key in names:
            setattr(dc, key, value)


def _default_path() -> Path | None:
    for cand in (os.environ.get("PICKUP_CONFIG"), Path.cwd() / "pickup.toml",
                 Path.home() / ".config" / "pickup" / "config.toml"):
        if cand and Path(cand).exists():
            return Path(cand)
    return None


def load_env_file(path: Path | None = None) -> None:
    """Seed os.environ from ~/.config/pickup/env (KEY=VALUE lines); never overrides."""
    p = path or ENV_FILE
    try:
        text = p.read_text(encoding="utf-8")
    except OSError:
        return
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def load_config(path: str | Path | None = None) -> Config:
    load_env_file()
    cfg = Config()
    p = Path(path) if path else _default_path()
    if p and p.exists():
        data = tomllib.loads(p.read_text(encoding="utf-8"))
        for name, cls in _SECTIONS.items():
            if isinstance(data.get(name), dict):
                _apply_section(getattr(cfg, name), data[name])
    for name, cls in _SECTIONS.items():
        sec = getattr(cfg, name)
        for f in fields(cls):
            env = f"PICKUP_{name.upper()}_{f.name.upper()}"
            if env in os.environ:
                setattr(sec, f.name, _coerce(getattr(sec, f.name), os.environ[env]))
    return cfg
