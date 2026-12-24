"""Watch for incoming calls on the Mac and tell the Hermes agent about them.

How it works
------------
* Phone.app (macOS 27) is the app that rings for Continuity calls. Its UI state
  is readable through the Accessibility tree via Hammerspoon (which already has
  Accessibility permission) — ``scripts/macos/phone_state.lua``.
* ``pickup watch`` polls that state about once a second. On the transition to
  ``incoming`` it POSTs a message to Hermes' OpenAI-compatible API server
  (default http://192.168.68.129:8642/v1/chat/completions, model ``ayaan``),
  which starts an agent turn — that is how the agent "sees" the call.

Alternatives (not needed): stream `log stream --predicate 'process == "callservicesd"'`
for TelephonyUtilities ring events, or the CallHistoryDB SQLite (TCC-protected).
"""
from __future__ import annotations

import logging
import os
import subprocess
import time
from pathlib import Path

from .config import Config

log = logging.getLogger("pickup.incoming")

_SCRIPTS = Path(__file__).resolve().parent.parent / "scripts" / "macos"
_HS = "/Applications/Hammerspoon.app/Contents/Frameworks/hs/hs"


def _hs_cli() -> str | None:
    import shutil
    return shutil.which("hs") or (_HS if Path(_HS).exists() else None)


def phone_state() -> tuple[str, str]:
    """(state, detail) from Phone.app's Accessibility tree. state = idle|confirm|active|incoming|unknown."""
    hs = _hs_cli()
    script = _SCRIPTS / "phone_state.lua"
    if not hs or not script.exists():
        return ("unknown", "")
    try:
        proc = subprocess.run([hs, "-c", f'return dofile("{script}")'],
                              capture_output=True, text=True, timeout=8)
    except Exception as exc:
        return ("unknown", str(exc)[:120])
    lines = [ln.strip() for ln in proc.stdout.splitlines()
             if ln.strip() and not ln.startswith("-- Loading extension")]
    if not lines or "|" not in lines[-1]:
        return ("unknown", lines[-1][:120] if lines else proc.stderr.strip()[:120])
    state, _, detail = lines[-1].partition("|")
    return (state.strip() or "unknown", detail.strip())


def notify_hermes(cfg: Config, text: str, timeout: float = 240.0) -> str:
    """POST a message to Hermes' API server; returns the agent's reply (or an error string)."""
    import requests

    key = os.environ.get(cfg.incoming.api_key_env, "")
    if not key:
        return f"missing {cfg.incoming.api_key_env}"
    payload = {"model": cfg.incoming.hermes_model,
               "messages": [{"role": "user", "content": text}], "stream": False}
    try:
        r = requests.post(cfg.incoming.hermes_url,
                          headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                          json=payload, timeout=timeout)
    except Exception as exc:
        return f"error: {exc}"
    if r.status_code != 200:
        return f"http {r.status_code}: {r.text[:200]}"
    try:
        return r.json()["choices"][0]["message"]["content"]
    except Exception:
        return r.text[:200]


def watch(cfg: Config, once: bool = False, interval: float | None = None) -> int:
    """Poll Phone.app state; on an incoming call notify Hermes."""
    interval = cfg.incoming.poll_s if interval is None else interval
    if once:
        state, detail = phone_state()
        print(f"{state}|{detail}")
        return 0
    prev = None
    log.info("watching Phone.app state every %.1fs (notify=%s)", interval, cfg.incoming.notify)
    while True:
        state, detail = phone_state()
        if state != prev:
            log.info("phone state: %s (%s)", state, detail[:80])
            if state == "incoming" and cfg.incoming.notify:
                prompt = cfg.incoming.prompt.format(caller=detail or "unknown")
                reply = notify_hermes(cfg, prompt)
                log.info("hermes reply: %s", (reply or "")[:200])
            prev = state
        time.sleep(interval)
