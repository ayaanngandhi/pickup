"""Environment checks: what is ready, what still needs a one-time set-up."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys

from .config import Config

OK = "ok  "
WARN = "warn"
FAIL = "FAIL"


def _line(status: str, name: str, detail: str = "") -> None:
    print(f"[{status}] {name}" + (f" — {detail}" if detail else ""))


def _have(module: str) -> bool:
    try:
        __import__(module)
        return True
    except Exception:
        return False


def accessibility_enabled() -> bool | None:
    """True/False on macOS, None off macOS."""
    if sys.platform != "darwin" or not shutil.which("osascript"):
        return None
    try:
        proc = subprocess.run(
            ["osascript", "-e", 'tell application "System Events" to get UI elements enabled'],
            capture_output=True, text=True, timeout=15)
        return proc.stdout.strip().lower() == "true"
    except Exception:
        return None


def run_doctor(cfg: Config) -> int:
    bad = 0
    _line(OK, "python", f"{sys.version.split()[0]} ({sys.executable})")
    for mod in ("numpy", "requests", "edge_tts", "sounddevice"):
        have = _have(mod)
        _line(OK if have else FAIL, f"import {mod}", "" if have else "pip install -e .")
        if not have:
            bad += 1
    _line(OK if shutil.which("afconvert") else "warn", "afconvert (mp3 decode)",
          "" if shutil.which("afconvert") else "only needed on macOS")

    # keys
    from .keys import KeyRing
    ring = KeyRing(state_path=cfg.live.key_state_file or None)
    gemini_avail, gemini_reason = ring.availability("gemini")
    gemini_total = len(ring.keys_for("gemini"))
    _line(
        OK if gemini_avail else WARN,
        "Gemini Live key pool (GEMINI_API_KEYS / GEMINI_API_KEY)",
        f"{len(ring.healthy_keys('gemini'))}/{gemini_total} healthy" if gemini_total else gemini_reason,
    )
    for label, env_name in (("stt key", cfg.stt.api_key_env), ("llm key", cfg.llm.api_key_env)):
        if not env_name:
            _line(OK, f"{label}", "not required (local endpoint)")
            continue
        if env_name == "GEMINI_API_KEY":
            present = gemini_avail
            detail = f"{len(ring.healthy_keys('gemini'))}/{gemini_total} healthy" if present else gemini_reason
        else:
            present = bool(os.environ.get(env_name))
            detail = "set" if present else "missing — put it in ~/.config/pickup/env"
        _line(OK if present else FAIL, f"env {env_name} ({label})", detail)
        if not present:
            bad += 1

    # audio
    if cfg.audio.backend in ("blackhole", "sounddevice"):
        try:
            from .audio import list_devices
            devices = list_devices()
            names = [d["name"] for d in devices]
            for spec in (cfg.audio.input_device, cfg.audio.output_device):
                found = any(spec.lower() in n.lower() for n in names)
                _line(OK if found else FAIL, f"audio device {spec!r}",
                      "found" if found else f"not present; devices: {names}")
                if not found:
                    bad += 1
        except Exception as exc:
            _line(FAIL, "audio devices", str(exc))
            bad += 1
    else:
        _line(OK, "audio backend", cfg.audio.backend)

    # macOS-specific
    if sys.platform == "darwin":
        acc = accessibility_enabled()
        _line(OK if acc else WARN, "Accessibility for osascript",
              "enabled" if acc else
              "NOT enabled — System Settings → Privacy & Security → Accessibility → + → /usr/bin/osascript")
    return 1 if bad else 0
