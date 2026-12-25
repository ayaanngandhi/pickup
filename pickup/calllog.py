"""Per-call logging: one folder per call on the NAS (with local fallback).

Folder layout:
    pickup-calls/<YYYY-MM-DD_HHMMSS>_<digits>/
        call.wav         — mixed caller + bot audio on the true call timeline (24 kHz mono PCM16)
        transcript.txt   — caller / bot / ask_toby lines
        meta.json        — start/end, number, backend/model, voice, task, session, turns, exit reason, duration
        call.log         — log lines captured during the call
"""
from __future__ import annotations

import errno
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import wave
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from .audio import resample, write_wav
from .config import Config

log = logging.getLogger("pickup")

CALLER_WAV_RATE = 16000
BOT_WAV_RATE = 24000
CALL_WAV_RATE = 24000


def infer_ended_by(end_reason: str, explicit: str = "") -> str:
    """Map an end_reason to a canonical ended_by value (agent|caller|timeout|unknown)."""
    if (explicit or "").strip():
        return explicit.strip()
    reason = (end_reason or "").strip().lower()
    if reason == "agent_hangup":
        return "agent"
    if reason in ("remote_hangup", "remote_close"):
        return "caller"
    if reason in ("max_duration", "max_seconds", "idle", "silence", "timeout", "go_away"):
        return "timeout"
    return "unknown"


def sanitize_digits(number: str | None, fallback: str = "local") -> str:
    if not number:
        return fallback
    digits = re.sub(r"[^0-9]", "", str(number))
    return digits or fallback


def _is_mountpoint(path: Path) -> bool:
    try:
        return os.path.ismount(str(path))
    except OSError:
        return False


def _probe_writable_dir(target: Path, timeout_s: float = 3.0) -> tuple[bool, str]:
    """Ensure ``target`` exists and can be written to, with a timeout for hung network mounts."""
    result: list[tuple[bool, str]] = []

    def _work() -> None:
        try:
            target.mkdir(parents=True, exist_ok=True)
            probe = target / f".pickup_probe_{os.getpid()}"
            probe.write_text("ok", encoding="utf-8")
            probe.unlink(missing_ok=True)
            result.append((True, ""))
        except PermissionError as exc:
            if exc.errno == errno.EPERM:
                result.append((False, "Operation not permitted — grant Pickup network-volume access"))
            else:
                result.append((False, str(exc)))
        except OSError as exc:
            if exc.errno == errno.EPERM:
                result.append((False, "Operation not permitted — grant Pickup network-volume access"))
            else:
                result.append((False, str(exc)))

    t = threading.Thread(target=_work, daemon=True)
    t.start()
    t.join(timeout=timeout_s)
    if t.is_alive() or not result:
        return False, f"timed out after {timeout_s:.0f}s accessing {target}"
    return result[0]


def _mounted_smbfs_points() -> list[Path]:
    """Parse ``/sbin/mount`` output for mounted smbfs paths without stat-blocking."""
    try:
        proc = subprocess.run(
            ["/sbin/mount"],
            capture_output=True,
            text=True,
            timeout=3,
        )
    except Exception:
        return []
    if proc.returncode != 0:
        return []
    points: list[Path] = []
    # macOS mount format: //guest:@192.168.68.129/Files on /Volumes/Files (smbfs, ...)
    for line in proc.stdout.splitlines():
        if "(smbfs" not in line:
            continue
        m = re.search(r"\s+on\s+(.+?)\s+\(smbfs", line)
        if m:
            points.append(Path(m.group(1)))
    return points


def _discover_mounted_nas_roots(cfg: Config) -> list[Path]:
    """Return candidate already-mounted NAS roots on macOS."""
    roots: list[Path] = []
    seen: set[str] = set()

    def _add(p: Path) -> None:
        key = str(p)
        if key not in seen:
            seen.add(key)
            roots.append(p)

    smbfs_mounts = _mounted_smbfs_points()
    preferred_names = ("Files", "nas-files", "nas-test")
    # Prioritize /Volumes/Files and known paths among active smbfs mounts
    for p in smbfs_mounts:
        if p == Path("/Volumes/Files"):
            _add(p)
    for p in smbfs_mounts:
        if p.name in preferred_names or p == Path(cfg.calllog.nas_mount_point).expanduser():
            _add(p)
    for p in smbfs_mounts:
        _add(p)

    return roots


def _try_mount_nas(cfg: Config) -> tuple[Path | None, str]:
    """Attempt mount_smbfs on macOS into nas_mount_point. Returns (mount_path, error)."""
    if sys.platform != "darwin":
        return None, "NAS auto-mount only supported on macOS"
    nas_url = (cfg.calllog.nas_url or "").strip()
    if not nas_url:
        return None, "no nas_url configured"
    mount_pt = Path(cfg.calllog.nas_mount_point).expanduser()
    try:
        mount_pt.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        return None, f"cannot create mount point {mount_pt}: {exc}"
    if _is_mountpoint(mount_pt):
        return mount_pt, ""
    try:
        proc = subprocess.run(
            ["/sbin/mount_smbfs", "-N", nas_url, str(mount_pt)],
            capture_output=True,
            text=True,
            timeout=8,
        )
    except FileNotFoundError:
        return None, "mount_smbfs not found"
    except subprocess.TimeoutExpired:
        return None, "mount_smbfs timed out"
    except Exception as exc:
        return None, str(exc)
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or f"exit {proc.returncode}").strip()
        return None, f"mount_smbfs failed: {err}"
    return mount_pt, ""


def resolve_calllog_base(cfg: Config) -> tuple[Path, str, str]:
    """Resolve the base directory for call folders.

    Returns ``(base_dir, storage_kind, fallback_reason)`` where:
      - ``storage_kind`` is ``"configured"``, ``"nas"``, or ``"local"``
      - ``fallback_reason`` is empty unless NAS/configured failed and fell back to local
    """
    local_base = Path(cfg.calllog.local_dir or "~/Library/Logs/pickup/calls").expanduser()
    subdir = (cfg.calllog.subdir or "pickup-calls").strip()

    explicit = (cfg.calllog.dir or "").strip()
    if explicit:
        explicit_path = Path(explicit).expanduser()
        ok, err = _probe_writable_dir(explicit_path)
        if ok:
            return explicit_path, "configured", ""
        local_base.mkdir(parents=True, exist_ok=True)
        return local_base, "local", err

    # Auto mode: check already-mounted NAS shares first
    last_err = ""
    if sys.platform == "darwin":
        for root in _discover_mounted_nas_roots(cfg):
            target = root / subdir if subdir else root
            ok, err = _probe_writable_dir(target)
            if ok:
                return target, "nas", ""
            last_err = err

        # Try mounting the configured SMB share
        mount_pt, mount_err = _try_mount_nas(cfg)
        if mount_pt is not None:
            target = mount_pt / subdir if subdir else mount_pt
            ok, err = _probe_writable_dir(target)
            if ok:
                return target, "nas", ""
            last_err = err
        elif mount_err and not last_err:
            last_err = mount_err
    else:
        last_err = "NAS mount not available on this platform"

    local_base.mkdir(parents=True, exist_ok=True)
    return local_base, "local", last_err


def _write_wav_safe(path: Path, samples: np.ndarray, rate: int) -> None:
    arr = np.asarray(samples, dtype=np.float32).reshape(-1)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.tmp"
    try:
        if arr.size == 0:
            with wave.open(str(tmp), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(rate)
                wf.writeframes(b"")
        else:
            write_wav(tmp, arr, rate)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


class _CallLogHandler(logging.Handler):
    def __init__(self, sink: list[str], lock: threading.Lock):
        super().__init__(level=logging.DEBUG)
        self._sink = sink
        self._lock = lock
        self.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s"))

    def emit(self, record: logging.LogRecord) -> None:
        try:
            msg = self.format(record)
        except Exception:
            msg = record.getMessage()
        with self._lock:
            self._sink.append(msg)


class CallLogger:
    """Buffers audio, transcript, metadata, and logs for one call and writes the folder on finish."""

    def __init__(
        self,
        cfg: Config,
        *,
        number: str | None = None,
        mode: str = "pipeline",
        backend: str = "",
        model: str = "",
        voice: str = "",
        task: str = "",
        session_id: str = "",
    ):
        self.cfg = cfg
        self.enabled = bool(getattr(cfg.calllog, "enabled", True))
        self.number = number or ""
        self.mode = mode
        self.backend = backend
        self.model = model
        self.voice = voice
        self.task = task or ""
        self.session_id = session_id or ""

        self._lock = threading.Lock()
        self._t0: float | None = None
        self._caller_segments: list[tuple[float, int, np.ndarray]] = []
        self._bot_segments: list[tuple[float, int, np.ndarray]] = []
        self._transcript_lines: list[str] = []
        self._log_lines: list[str] = []
        self._handler: _CallLogHandler | None = None
        self._started_dt: datetime | None = None
        self.folder: Path | None = None
        self.storage: str = ""
        self.fallback_reason: str = ""

    def start(self) -> None:
        self._started_dt = datetime.now(timezone.utc).astimezone()
        self._t0 = time.monotonic()
        if not self.enabled:
            return
        self._handler = _CallLogHandler(self._log_lines, self._lock)
        logging.getLogger("pickup").addHandler(self._handler)

    def _offset_now(self) -> float:
        now = time.monotonic()
        if self._t0 is None:
            self._t0 = now
            return 0.0
        return max(0.0, now - self._t0)

    def add_caller_audio(self, samples: np.ndarray, sample_rate: int = CALLER_WAV_RATE) -> None:
        if not self.enabled or samples is None:
            return
        arr = np.asarray(samples, dtype=np.float32).reshape(-1)
        if not arr.size:
            return
        rate = int(sample_rate) if sample_rate else CALLER_WAV_RATE
        offset_s = self._offset_now()
        with self._lock:
            self._caller_segments.append((offset_s, rate, arr.copy()))

    def add_bot_audio(self, samples: np.ndarray, sample_rate: int = BOT_WAV_RATE) -> None:
        if not self.enabled or samples is None:
            return
        arr = np.asarray(samples, dtype=np.float32).reshape(-1)
        if not arr.size:
            return
        rate = int(sample_rate) if sample_rate else BOT_WAV_RATE
        offset_s = self._offset_now()
        with self._lock:
            self._bot_segments.append((offset_s, rate, arr.copy()))

    def add_transcript(self, role: str, text: str) -> None:
        if not self.enabled:
            return
        cleaned = (text or "").strip()
        if not cleaned:
            return
        with self._lock:
            self._transcript_lines.append(f"{role}: {cleaned}")

    def add_event(self, text: str) -> None:
        """Append a standalone event line (e.g. '[agent ended call: ...]') to transcript.txt."""
        if not self.enabled:
            return
        cleaned = (text or "").strip()
        if not cleaned:
            return
        with self._lock:
            self._transcript_lines.append(cleaned)

    def finish(
        self,
        *,
        turns: list[Any],
        end_reason: str,
        duration_s: float,
        ended_by: str = "",
        extra_meta: dict[str, Any] | None = None,
    ) -> Path | None:
        ended_dt = datetime.now(timezone.utc).astimezone()
        started_dt = self._started_dt or ended_dt

        if self._handler is not None:
            try:
                logging.getLogger("pickup").removeHandler(self._handler)
            except Exception:
                pass
            self._handler = None

        if not self.enabled:
            return None

        stamp = started_dt.strftime("%Y-%m-%d_%H%M%S")
        digits = sanitize_digits(self.number, fallback=self.mode or "local")
        folder_name = f"{stamp}_{digits}"

        base_dir, storage, fallback_reason = resolve_calllog_base(self.cfg)
        folder = base_dir / folder_name
        # Avoid collisions if two calls start in the same second
        if folder.exists():
            suffix = 1
            while (base_dir / f"{folder_name}_{suffix}").exists():
                suffix += 1
            folder = base_dir / f"{folder_name}_{suffix}"

        try:
            folder.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            # Final fallback to local_dir if mkdir failed on NAS
            fallback_reason = str(exc)
            storage = "local"
            local_base = Path(self.cfg.calllog.local_dir or "~/Library/Logs/pickup/calls").expanduser()
            folder = local_base / folder_name
            folder.mkdir(parents=True, exist_ok=True)

        if storage == "local" and fallback_reason:
            warn_msg = f"calllog: NAS write failed ({fallback_reason}) -> wrote locally: {folder}"
            log.warning(warn_msg)
            with self._lock:
                self._log_lines.append(warn_msg)

        with self._lock:
            caller_segments = list(self._caller_segments)
            bot_segments = list(self._bot_segments)
            transcript_lines = list(self._transcript_lines)
            log_lines = list(self._log_lines)

        caller_audio_s = sum(len(seg) / float(rate) for _, rate, seg in caller_segments if rate > 0)
        bot_audio_s = sum(len(seg) / float(rate) for _, rate, seg in bot_segments if rate > 0)

        def _place_track(segments: list[tuple[float, int, np.ndarray]]) -> tuple[list[tuple[int, np.ndarray]], int]:
            placed: list[tuple[int, np.ndarray]] = []
            cursor = 0
            for offset_s, rate, seg in segments:
                if seg.size == 0 or rate <= 0:
                    continue
                seg_24k = resample(seg, rate, CALL_WAV_RATE) if rate != CALL_WAV_RATE else seg
                if seg_24k.size == 0:
                    continue
                target_idx = int(round(max(0.0, float(offset_s)) * CALL_WAV_RATE))
                start_idx = max(target_idx, cursor)
                placed.append((start_idx, seg_24k))
                cursor = start_idx + seg_24k.size
            return placed, cursor

        placed_caller, caller_end = _place_track(caller_segments)
        placed_bot, bot_end = _place_track(bot_segments)

        dur_samples = int(round(max(0.0, float(duration_s)) * CALL_WAV_RATE))
        total_samples = max(caller_end, bot_end, dur_samples) if (placed_caller or placed_bot or dur_samples > 0) else 0
        if total_samples > 0:
            mix = np.zeros(total_samples, dtype=np.float32)
            for start_idx, seg_24k in placed_caller:
                mix[start_idx:start_idx + seg_24k.size] += seg_24k
            for start_idx, seg_24k in placed_bot:
                mix[start_idx:start_idx + seg_24k.size] += seg_24k
            np.clip(mix, -1.0, 1.0, out=mix)
        else:
            mix = np.zeros(0, dtype=np.float32)

        _write_wav_safe(folder / "call.wav", mix, CALL_WAV_RATE)
        (folder / "transcript.txt").write_text(
            "\n".join(transcript_lines) + ("\n" if transcript_lines else ""),
            encoding="utf-8",
        )

        call_wav_dur_s = round(total_samples / float(CALL_WAV_RATE), 3)
        meta: dict[str, Any] = {
            "started_at": started_dt.isoformat(),
            "ended_at": ended_dt.isoformat(),
            "number": self.number,
            "mode": self.mode,
            "backend": self.backend,
            "model": self.model,
            "voice": self.voice,
            "task": self.task,
            "session_id": self.session_id,
            "turns": [{"caller": getattr(t, "caller", ""), "bot": getattr(t, "bot", "")} for t in turns],
            "turn_count": len(turns),
            "end_reason": end_reason,
            "ended_by": infer_ended_by(end_reason, ended_by),
            "duration_s": round(float(duration_s), 3),
            "caller_audio_s": round(caller_audio_s, 3),
            "bot_audio_s": round(bot_audio_s, 3),
            "audio": {
                "file": "call.wav",
                "rate": CALL_WAV_RATE,
                "duration_s": call_wav_dur_s,
            },
            "storage": storage,
            "fallback_reason": fallback_reason,
        }
        if extra_meta:
            meta.update(extra_meta)

        (folder / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        (folder / "call.log").write_text(
            "\n".join(log_lines) + ("\n" if log_lines else ""),
            encoding="utf-8",
        )

        self.folder = folder
        self.storage = storage
        self.fallback_reason = fallback_reason
        log.info("calllog saved (%s): %s", storage, folder)
        return folder


def _scan_call_dir(base: Path, storage: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not base.is_dir():
        return rows
    try:
        entries = list(base.iterdir())
    except OSError:
        return rows
    for entry in entries:
        if not entry.is_dir() or entry.name.startswith("."):
            continue
        meta_file = entry / "meta.json"
        meta: dict[str, Any] = {}
        if meta_file.is_file():
            try:
                meta = json.loads(meta_file.read_text(encoding="utf-8"))
            except Exception:
                meta = {}
        rows.append({
            "name": entry.name,
            "path": str(entry),
            "storage": storage,
            "started_at": meta.get("started_at", ""),
            "number": meta.get("number", ""),
            "mode": meta.get("mode", ""),
            "backend": meta.get("backend", ""),
            "duration_s": meta.get("duration_s", 0.0),
            "turn_count": meta.get("turn_count", 0),
            "end_reason": meta.get("end_reason", ""),
            "ended_by": meta.get("ended_by") or infer_ended_by(meta.get("end_reason", "")),
        })
    return rows


def list_call_logs(cfg: Config, limit: int = 20) -> list[dict[str, Any]]:
    """List recent call log folders from configured/NAS and local fallback directories."""
    rows: list[dict[str, Any]] = []
    seen_paths: set[str] = set()

    def _add_from(base: Path, storage: str) -> None:
        for r in _scan_call_dir(base, storage):
            if r["path"] not in seen_paths:
                seen_paths.add(r["path"])
                rows.append(r)

    explicit = (cfg.calllog.dir or "").strip()
    if explicit:
        _add_from(Path(explicit).expanduser(), "configured")
    elif sys.platform == "darwin":
        subdir = (cfg.calllog.subdir or "pickup-calls").strip()
        for root in _discover_mounted_nas_roots(cfg):
            target = root / subdir if subdir else root
            _add_from(target, "nas")

    local_base = Path(cfg.calllog.local_dir or "~/Library/Logs/pickup/calls").expanduser()
    _add_from(local_base, "local")

    rows.sort(key=lambda r: (r.get("started_at") or r["name"]), reverse=True)
    return rows[:limit] if limit > 0 else rows


def sync_local_calls_to_nas(cfg: Config) -> dict[str, Any]:
    """Copy call folders from local_dir to NAS (or configured dir) when available."""
    local_base = Path(cfg.calllog.local_dir or "~/Library/Logs/pickup/calls").expanduser()
    target_base, storage, err = resolve_calllog_base(cfg)
    if storage == "local":
        return {"ok": False, "copied": [], "skipped": [], "error": err or "NAS unavailable"}

    copied: list[str] = []
    skipped: list[str] = []
    errors: list[str] = []
    if not local_base.is_dir():
        return {"ok": True, "copied": copied, "skipped": skipped, "errors": errors, "target": str(target_base)}

    for entry in sorted(local_base.iterdir()):
        if not entry.is_dir() or entry.name.startswith("."):
            continue
        dst = target_base / entry.name
        if dst.exists():
            skipped.append(entry.name)
            continue
        try:
            shutil.copytree(entry, dst)
            copied.append(entry.name)
        except OSError as exc:
            errors.append(f"{entry.name}: {exc}")

    return {
        "ok": not errors,
        "copied": copied,
        "skipped": skipped,
        "errors": errors,
        "target": str(target_base),
    }
