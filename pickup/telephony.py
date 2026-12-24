"""Telephony control: how the call is placed and ended.

``MacDialer`` hands a number to FaceTime, which dials through the iPhone's
cellular line via Continuity ("Calls on Other Devices"). macOS shows a
confirmation banner for URL-scheme calls — we click it with System Events
(needs Accessibility permission for the process running osascript).

Only ``tel://`` uses the phone line (``facetime://`` is data-only and cannot
reach non-Apple numbers). macOS strips * and # from URL schemes.
"""
from __future__ import annotations

import re
import subprocess
import time
from abc import ABC, abstractmethod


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


class MacDialer(Dialer):
    """FaceTime + Continuity (iPhone cellular line)."""

    def __init__(self, confirm_timeout: float = 8.0, manual: bool = False):
        self.confirm_timeout = confirm_timeout
        self.manual = manual

    def dial(self, number: str) -> None:
        digits = normalize_number(number)
        subprocess.run(["open", f"tel://{digits}"], check=False)
        if self.manual:
            input(f"Dialling {digits} through FaceTime — press Enter once the call is connected... ")
            return
        deadline = time.monotonic() + self.confirm_timeout
        last = ""
        while time.monotonic() < deadline:
            code, out, err = _osascript(_CONFIRM_BANNER)
            if code == 0 and out.startswith("clicked"):
                return
            last = (out or err)[:200]
            if "assistive access" in (out + err).lower():
                raise DialerError(
                    "Accessibility permission is not granted to osascript. System Settings -> "
                    "Privacy & Security -> Accessibility -> add /usr/bin/osascript (or run with --manual)."
                )
            time.sleep(0.4)
        raise DialerError(
            f"could not confirm the call banner in {self.confirm_timeout:.0f}s ({last}). "
            "Use --manual to confirm by hand, or check Accessibility permission."
        )

    def hangup(self) -> None:
        try:
            _osascript(_HANGUP, timeout=10.0)
        except Exception:
            pass
