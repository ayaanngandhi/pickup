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
    silence_s: float = 0.5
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
    backend: str = "openai_compat"  # openai_compat | nvidia | echo | gemini_live_1 | gemini_live_duplex_1
    base_url: str = "http://127.0.0.1:11434/v1"
    model: str = "llama3.2"
    api_key_env: str = "OPENAI_API_KEY"
    system: str = (
        "You are an AI assistant on a live phone call. "
        "Keep replies to one or two short, natural spoken sentences. If you did not "
        "catch something, ask briefly. Never mention that you are reading text."
    )
    temperature: float = 0.4
    max_history: int = 16
    # Extra request headers (some gateways want a session id or custom User-Agent).
    headers: dict[str, str] = field(default_factory=dict)
    # Optional session continuation header (sends X-Hermes-Session-Id; omits local history).
    session_id: str = ""
    # Optional extra model_options dict passed in the JSON request body.
    model_options: dict[str, Any] = field(default_factory=dict)
    # Optional extra top-level JSON fields merged into the chat-completions payload.
    extra_body: dict[str, Any] = field(default_factory=dict)


@dataclass
class TtsConfig:
    backend: str = "edge"  # edge | kokoro | kitten | chatterbox | f5 | silent | gemini_live_1 | gemini_live_duplex_1
    voice: str = "en-IN-PrabhatNeural"
    voice_hi: str = "hi-IN-MadhurNeural"  # used automatically when the reply contains Devanagari
    rate: str = "+0%"
    worker_python: str = ""  # optional isolated venv python for local TTS backends (kokoro/kitten/chatterbox/f5)
    ref_audio: str = ""  # optional reference wav for zero-shot engines (chatterbox, f5)


@dataclass
class CallConfig:
    greeting: str = "Hello, this is an AI assistant calling."
    max_seconds: float = 240.0
    idle_hangup_s: float = 15.0
    listen_timeout_s: float = 20.0
    answer_timeout_s: float = 45.0
    task: str = ""  # inline task briefing (PICKUP_CALL_TASK)
    task_file: str = ""  # path to task briefing markdown/text file (PICKUP_CALL_TASK_FILE)
    session: str = ""  # initiating agent session id (PICKUP_CALL_SESSION)


@dataclass
class IncomingConfig:
    poll_s: float = 1.0
    notify: bool = True
    hermes_url: str = "http://127.0.0.1:8642/v1/chat/completions"
    hermes_model: str = "default"
    api_key_env: str = "HERMES_API_SERVER_KEY"
    prompt: str = ("[pickup] Incoming call ringing on the Mac (caller: {caller}, "
                   "from the Phone.app accessibility state).")


@dataclass
class LiveConfig:
    api_key_env: str = "GEMINI_API_KEY"
    key_state_file: str = ""  # empty = ~/.config/pickup/key_state.json (or PICKUP_KEY_STATE_FILE)
    voice: str = "Rami"  # default voice for gemini-live-1 (BidiGenerateContent)
    duplex_voice: str = "Rami"  # default voice for gemini-live-duplex-1 (Interactions Live)
    language: str = "en-US"
    thinking_level: str = ""
    system: str = ""  # optional override; empty uses default live phone persona
    toby_url: str = ""  # empty falls back to incoming.hermes_url
    toby_model: str = ""  # empty falls back to incoming.hermes_model
    toby_api_key_env: str = "HERMES_API_SERVER_KEY"
    toby_session_id: str = ""  # empty falls back to llm.session_id
    default_session_id: str = "pickup-live"
    enable_toby_tool: bool = True
    phone_poll_s: float = 1.0
    silence_hangup_s: float = 0.0  # 0 falls back to call.idle_hangup_s
    duplex_barge_in: bool = True  # client-side barge-in for gemini-live-duplex-1 (omits output.interrupted)
    duplex_barge_in_energy: float = 0.0  # RMS threshold; 0.0 reuses vad.energy
    duplex_barge_in_min_s: float = 0.2  # consecutive caller speech (s) required to interrupt bot playback


@dataclass
class CallLogConfig:
    enabled: bool = True
    dir: str = ""  # empty = auto (detect/mount NAS share if nas_url set, fallback to local_dir)
    nas_url: str = ""  # optional SMB share URL, e.g. "//guest@nas.local/Files"
    nas_mount_point: str = "~/Library/Caches/pickup-nas"
    subdir: str = "pickup-calls"
    local_dir: str = "~/Library/Logs/pickup/calls"


@dataclass
class Config:
    audio: AudioConfig = field(default_factory=AudioConfig)
    vad: VadConfig = field(default_factory=VadConfig)
    stt: SttConfig = field(default_factory=SttConfig)
    llm: LlmConfig = field(default_factory=LlmConfig)
    tts: TtsConfig = field(default_factory=TtsConfig)
    call: CallConfig = field(default_factory=CallConfig)
    incoming: IncomingConfig = field(default_factory=IncomingConfig)
    live: LiveConfig = field(default_factory=LiveConfig)
    calllog: CallLogConfig = field(default_factory=CallLogConfig)


_SECTIONS: dict[str, type] = {
    "audio": AudioConfig,
    "vad": VadConfig,
    "stt": SttConfig,
    "llm": LlmConfig,
    "tts": TtsConfig,
    "call": CallConfig,
    "incoming": IncomingConfig,
    "live": LiveConfig,
    "calllog": CallLogConfig,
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


def resolve_config_path(path: str | Path | None = None) -> Path:
    """Return the config path to read/write (defaults to ~/.config/pickup/config.toml)."""
    if path:
        return Path(path)
    found = _default_path()
    if found is not None:
        return found
    return Path.home() / ".config" / "pickup" / "config.toml"


def _toml_value(val: Any) -> str:
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, (int, float)):
        return str(val)
    if isinstance(val, dict):
        items = ", ".join(f"{k} = {_toml_value(v)}" for k, v in val.items())
        return "{ " + items + " }" if items else "{}"
    if isinstance(val, list):
        return "[" + ", ".join(_toml_value(v) for v in val) + "]"
    s = str(val).replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")
    return f'"{s}"'


def update_config_file(updates: dict[str, dict[str, Any]],
                       path: str | Path | None = None) -> Path:
    """Update specific keys in TOML sections while preserving comments and other keys."""
    import re

    p = resolve_config_path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    text = p.read_text(encoding="utf-8") if p.exists() else ""
    lines = text.splitlines()

    sec_re = re.compile(r"^\s*\[([A-Za-z0-9_.-]+)\]\s*(?:#.*)?$")
    key_re = re.compile(r"^(\s*)([A-Za-z0-9_-]+)(\s*=\s*)(.*)$")

    for section, kv in updates.items():
        if not kv:
            continue
        remaining = dict(kv)
        sec_start = None
        sec_end = len(lines)
        for i, line in enumerate(lines):
            m = sec_re.match(line)
            if m:
                if sec_start is not None:
                    sec_end = i
                    break
                if m.group(1) == section:
                    sec_start = i
        if sec_start is None:
            if lines and lines[-1].strip():
                lines.append("")
            lines.append(f"[{section}]")
            for k, v in remaining.items():
                lines.append(f"{k} = {_toml_value(v)}")
            continue

        # Update existing keys in-place inside [section]
        for i in range(sec_start + 1, sec_end):
            m = key_re.match(lines[i])
            if m and m.group(2) in remaining:
                k = m.group(2)
                lines[i] = f"{m.group(1)}{k} = {_toml_value(remaining.pop(k))}"

        # Insert any remaining keys before trailing blank lines of the section
        if remaining:
            insert_at = sec_end
            while insert_at > sec_start + 1 and not lines[insert_at - 1].strip():
                insert_at -= 1
            new_lines = [f"{k} = {_toml_value(v)}" for k, v in remaining.items()]
            lines[insert_at:insert_at] = new_lines

    out = "\n".join(lines) + ("\n" if lines else "")
    p.write_text(out, encoding="utf-8")
    return p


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
