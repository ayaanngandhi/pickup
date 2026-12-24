"""Telephony control: how the call is placed and ended.

``MacDialer`` hands a number to FaceTime, which dials through the iPhone's
cellular line via Continuity ("Calls on Other Devices"). macOS shows a
confirmation banner for URL-scheme calls — we click it with System Events
(needs Accessibility permission for the process running osascript).

Only ``tel://`` uses the phone line (``facetime://`` is data-only and cannot
reach non-Apple numbers). macOS strips * and # from URL schemes.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import time
from abc import ABC, abstractmethod
from pathlib import Path


class DialerError(RuntimeError):
    pass


class Dialer(ABC):
    @abstractmethod
    def dial(self, number: str) -> None: ...

    @abstractmethod
    def hangup(self) -> None: ...


class MockDialer(Dialer):
    def __init__(self) -> None:
        self.calls: list[str] = []
        self.hangups = 0

    def dial(self, number: str) -> None:
        self.calls.append(number)

    def hangup(self) -> None:
        self.hangups += 1


def normalize_number(number: str) -> str:
    """Keep a leading + and digits only — what tel:// accepts."""
    digits = re.sub(r"[^\d+]", "", number or "")
    if not digits:
        raise DialerError(f"not a phone number: {number!r}")
    if digits.count("+") > 1 or ("+" in digits and not digits.startswith("+")):
        raise DialerError(f"not a phone number: {number!r}")
    return digits


def _osascript(source: str, timeout: float = 15.0) -> tuple[int, str, str]:
    proc = subprocess.run(["osascript", "-e", source], capture_output=True, text=True, timeout=timeout)
    return proc.returncode, proc.stdout.strip(), proc.stderr.strip()


# Click the confirmation button of a Notification Center banner.
_CONFIRM_BANNER = r'''
tell application "System Events"
    if not (exists process "NotificationCenter") then return "no-notificationcenter"
    tell process "NotificationCenter"
        set hits to {}
        try
            repeat with w in windows
                try
                    repeat with e in (entire contents of w)
                        try
                            set r to role of e
                            set n to ""
                            try
                                set n to name of e
                            end try
                            if r is "AXButton" then
                                if n is "Call" or n is "OK" or n is "Open" or n is "Dial" or n is "Accept" then
                                    click e
                                    return "clicked:" & n
                                end if
                                set d to ""
                                try
                                    set d to description of e
                                end try
                                if d is "Call" or d is "Dial" then
                                    click e
                                    return "clicked-desc:" & d
                                end if
                            end if
                        end try
                    end repeat
                end try
            end repeat
        end try
    end tell
end tell
return "no-button"
'''

# Best-effort end-call: the FaceTime "End" / "End Call" button or menu item.
_HANGUP = r'''
tell application "System Events"
    if not (exists process "FaceTime") then return "no-facetime"
    tell process "FaceTime"
        set fronts to frontmost of it
        repeat with w in windows
            try
                repeat with e in (entire contents of w)
                    try
                        if role of e is "AXButton" then
                            set d to ""
                            try
                                set d to description of e
                            end try
                            set n to ""
                            try
                                set n to name of e
                            end try
                            if n contains "End" or d contains "End" or d contains "Hang" or n contains "Hang" then
                                click e
                                return "clicked:" & n & "/" & d
                            end if
                        end if
                    end try
                end repeat
            end try
        end repeat
        -- menu bar fallback
        try
            repeat with mb in menu bar items of menu bar 1
                try
                    repeat with mi in menu items of menu 1 of mb
                        try
                            if (name of mi contains "End") or (name of mi contains "Hang Up") then
                                click mi
                                return "menu:" & (name of mi)
                            end if
                        end try
                    end repeat
                end try
            end repeat
        end try
    end tell
end tell
return "no-hangup-control"
'''


## macOS 27 note: `tel://` opens the Phone app, which shows a "Click to Call" popover
## with a Call button. Hammerspoon (Accessibility granted) can press it through its
## AX API — scripts/macos/phone_confirm.lua / phone_hangup.lua — via the `hs` CLI.
HS_CLI = "/Applications/Hammerspoon.app/Contents/Frameworks/hs/hs"
_LUA_DIR = Path(__file__).resolve().parent.parent / "scripts" / "macos"


def _hs_cli() -> str | None:
    if shutil.which("hs"):
        return shutil.which("hs")
    if Path(HS_CLI).exists():
        return HS_CLI
    return None


def _hs_lua(name: str, timeout: float = 10.0) -> str | None:
    """Run scripts/macos/<name> through Hammerspoon; return its result line or None."""
    hs = _hs_cli()
    script = _LUA_DIR / name
    if not hs or not script.exists():
        return None
    try:
        proc = subprocess.run([hs, "-c", f"return dofile({json.dumps(str(script))})"],
                              capture_output=True, text=True, timeout=timeout)
    except Exception:
        return None
    lines = [ln.strip() for ln in proc.stdout.splitlines()
             if ln.strip() and not ln.startswith("-- Loading extension")]
    return lines[-1] if lines else None


class MacDialer(Dialer):
    """Place/end a call on the paired iPhone through the Mac."""

    def __init__(self, confirm_timeout: float = 12.0, manual: bool = False):
        self.confirm_timeout = confirm_timeout
        self.manual = manual

    def dial(self, number: str) -> None:
        digits = normalize_number(number)
        subprocess.run(["open", f"tel://{digits}"], check=False)
        if self.manual:
            input(f"Dialling {digits} — press Enter once the call is connected... ")
            return
        deadline = time.monotonic() + self.confirm_timeout
        last = ""
        while time.monotonic() < deadline:
            res = _hs_lua("phone_confirm.lua")
            if res and res.startswith("pressed"):
                return
            if res is not None:
                last = res  # Phone app is up but the popover/button is not there yet
            else:
                code, out, err = _osascript(_CONFIRM_BANNER)  # older macOS fallback
                if code == 0 and out.startswith("clicked"):
                    return
                last = (out or err or "no hs, no banner")[:200]
            time.sleep(0.5)
        raise DialerError(
            f"could not confirm the call in {self.confirm_timeout:.0f}s ({last}). "
            "Use --manual to confirm by hand."
        )

    def hangup(self) -> None:
        for _ in range(6):
            res = _hs_lua("phone_hangup.lua")
            if res and res.startswith("pressed"):
                return
            if res == "no-phone-app":
                return
            time.sleep(0.4)
        try:
            _osascript(_HANGUP, timeout=10.0)
        except Exception:
            pass
