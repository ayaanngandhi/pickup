"""Audio I/O: a tiny interface plus two backends.

- ``SoundDeviceIO``  — real devices through PortAudio (BlackHole 2ch in production).
- ``FileIO``         — scripted caller audio for offline tests / demos.

Everything is float32 mono. Caller audio is read at ``in_rate`` (16 kHz); bot
speech is written at ``out_rate`` (24 kHz, what edge-tts produces natively).
"""
from __future__ import annotations

import io
import subprocess
import time
import wave
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Iterable

import numpy as np


class AudioError(RuntimeError):
    pass


class AudioIO(ABC):
    in_rate: int
    out_rate: int

    @abstractmethod
    def start(self) -> None: ...

    @abstractmethod
    def close(self) -> None: ...

    @abstractmethod
    def read(self, frames: int) -> np.ndarray:
        """Block until ``frames`` samples of caller audio (float32 mono)."""

    @abstractmethod
    def write(self, samples: np.ndarray) -> None:
        """Play ``samples`` (float32 mono at out_rate) to the call; blocks until done."""

    def drain(self, seconds: float = 0.0) -> None:
        """Discard buffered input (a loopback device hears our own write — drop the echo)."""
        return None


class SoundDeviceIO(AudioIO):
    """Real audio devices via python-sounddevice (PortAudio).

    Streams open at ``hw_rate`` (48 kHz — BlackHole's native rate) and are
    resampled in software to ``in_rate`` (16 kHz for STT) / from ``out_rate``
    (24 kHz from edge-tts), because the virtual device may not accept 16 kHz.
    """

    def __init__(self, input_device: str, output_device: str, in_rate: int = 16000,
                 out_rate: int = 24000, block_ms: int = 30, hw_rate: int = 48000):
        self.input_device = input_device
        self.output_device = output_device
        self.in_rate = in_rate
        self.out_rate = out_rate
        self.block_ms = block_ms
        self.hw_rate = hw_rate
        self._in = None
        self._out = None
        self._out_channels = 1

    @staticmethod
    def _find(sd, spec: str, *, kind: str) -> int:
        """Resolve a device by index (int), exact name, or substring."""
        devices = sd.query_devices()
        key = "max_input_channels" if kind == "input" else "max_output_channels"
        if isinstance(spec, int) or (isinstance(spec, str) and spec.isdigit()):
            idx = int(spec)
            if devices[idx][key] < 1:
                raise AudioError(f"device {idx} ({devices[idx]['name']}) has no {kind} channels")
            return idx
        needle = str(spec).lower()
        exact, partial = [], []
        for i, d in enumerate(devices):
            if d[key] < 1:
                continue
            name = d["name"].lower()
            if name == needle:
                exact.append(i)
            elif needle in name:
                partial.append(i)
        if exact:
            return exact[0]
        if partial:
            return partial[0]
        raise AudioError(
            f"no {kind} device matching {spec!r}. Available: "
            + ", ".join(f"[{i}] {d['name']}" for i, d in enumerate(devices) if d[key] >= 1)
        )

    def start(self) -> None:
        try:
            import sounddevice as sd
        except Exception as exc:  # pragma: no cover - import guard
            raise AudioError(f"sounddevice not available: {exc}") from exc
        in_idx = self._find(sd, self.input_device, kind="input")
        out_idx = self._find(sd, self.output_device, kind="output")
        out_dev = sd.query_devices()[out_idx]
        self._out_channels = 2 if out_dev["max_output_channels"] >= 2 else 1
        self._in = sd.InputStream(device=in_idx, channels=1, samplerate=self.hw_rate,
                                  dtype="float32", blocksize=int(self.hw_rate * self.block_ms / 1000))
        self._out = sd.OutputStream(device=out_idx, channels=self._out_channels, samplerate=self.hw_rate,
                                    dtype="float32", blocksize=0)
        self._in.start()
        self._out.start()

    def close(self) -> None:
        for stream in (self._in, self._out):
            if stream is not None:
                try:
                    stream.stop()
                    stream.close()
                except Exception:
                    pass
        self._in = self._out = None

    def read(self, frames: int) -> np.ndarray:
        hw_frames = max(1, int(round(frames * self.hw_rate / self.in_rate)))
        data, _overflowed = self._in.read(hw_frames)
        x = np.asarray(data[:, 0], dtype=np.float32)
        if self.hw_rate != self.in_rate:
            x = resample(x, self.hw_rate, self.in_rate)
            if x.size < frames:
                x = np.pad(x, (0, frames - x.size))
            x = x[:frames]
        return x

    def write(self, samples: np.ndarray) -> None:
        arr = np.asarray(samples, dtype=np.float32).reshape(-1)
        if not arr.size:
            return
        if self.hw_rate != self.out_rate:
            arr = resample(arr, self.out_rate, self.hw_rate)
        if self._out_channels == 2:
            self._out.write(np.column_stack([arr, arr]))
        else:
            self._out.write(arr.reshape(-1, 1))

    def drain(self, seconds: float = 0.0) -> None:
        """Discard whatever input is buffered right now, for up to ``seconds``.

        BlackHole is a loopback: everything written to its output shows up on its
        input, so while we speak our own TTS sits in the capture buffer. Read it
        out as fast as it is available (never block waiting for more).
        """
        if self._in is None:
            return
        end = time.monotonic() + max(0.0, seconds)
        n = max(1, int(self.hw_rate * 0.03))
        while True:
            try:
                avail = int(getattr(self._in, "read_available", 0) or 0)
            except Exception:
                avail = 0
            if avail >= n:
                self._in.read(n)
            elif time.monotonic() >= end:
                break
            else:
                time.sleep(0.01)


class FileIO(AudioIO):
    """Offline backend: replays ``caller_audio`` as the caller, collects what we say.

    When the caller audio runs out, reads return silence. ``written`` holds every
    float32 block passed to :meth:`write`, so a test can inspect the bot's speech.
    """

    def __init__(self, caller_audio: Iterable[float] | np.ndarray | None = None,
                 in_rate: int = 16000, out_rate: int = 24000, tail_silence_s: float = 0.0):
        self.caller_audio = np.asarray([] if caller_audio is None else caller_audio, dtype=np.float32)
        if tail_silence_s > 0:
            self.caller_audio = np.concatenate(
                [self.caller_audio, np.zeros(int(tail_silence_s * in_rate), dtype=np.float32)])
        self.in_rate = in_rate
        self.out_rate = out_rate
        self._pos = 0
        self.written: list[np.ndarray] = []
        self.started = False
        self.closed = False

    def start(self) -> None:
        self.started = True

    def close(self) -> None:
        self.closed = True

    def read(self, frames: int) -> np.ndarray:
        if self._pos >= len(self.caller_audio):
            time.sleep(0.002)  # let a test's stop flag / deadline breathe
            return np.zeros(frames, dtype=np.float32)
        chunk = self.caller_audio[self._pos:self._pos + frames]
        self._pos += len(chunk)
        if len(chunk) < frames:
            chunk = np.pad(chunk, (0, frames - len(chunk)))
        return chunk.astype(np.float32, copy=False)

    def write(self, samples: np.ndarray) -> None:
        self.written.append(np.asarray(samples, dtype=np.float32).copy())

    @property
    def spoken(self) -> np.ndarray:
        return np.concatenate(self.written) if self.written else np.zeros(0, dtype=np.float32)


def list_devices() -> list[dict]:
    """Return PortAudio's device list (name, channels, rate) without raising."""
    try:
        import sounddevice as sd
    except Exception:
        return []
    out = []
    for i, d in enumerate(sd.query_devices()):
        out.append({"index": i, "name": d["name"], "hostapi": d.get("hostapi"),
                    "in": d["max_input_channels"], "out": d["max_output_channels"],
                    "default_sr": d.get("default_samplerate")})
    return out


# --- wav helpers ------------------------------------------------------------

def to_wav_bytes(samples: np.ndarray, rate: int) -> bytes:
    pcm = (np.clip(np.asarray(samples, dtype=np.float32), -1.0, 1.0) * 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def write_wav(path: str | Path, samples: np.ndarray, rate: int) -> None:
    Path(path).write_bytes(to_wav_bytes(samples, rate))


def read_wav(path: str | Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as wf:
        channels, width, rate = wf.getnchannels(), wf.getsampwidth(), wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    if width != 2:
        raise AudioError(f"only 16-bit wav supported, got {width * 8}-bit")
    data = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if channels > 1:
        data = data.reshape(-1, channels).mean(axis=1)
    return data.astype(np.float32), rate


def resample(samples: np.ndarray, sr_from: int, sr_to: int) -> np.ndarray:
    """Linear-interpolation resample (good enough for voice-band audio)."""
    samples = np.asarray(samples, dtype=np.float32)
    if sr_from == sr_to or samples.size == 0:
        return samples
    n = int(round(samples.size * sr_to / sr_from))
    if n <= 0:
        return np.zeros(0, dtype=np.float32)
    x_old = np.linspace(0.0, 1.0, samples.size, dtype=np.float64)
    x_new = np.linspace(0.0, 1.0, n, dtype=np.float64)
    return np.interp(x_new, x_old, samples).astype(np.float32)


# --- macOS system audio routing (Hammerspoon hs CLI) ------------------------
# The Phone app plays the call through the *system default* output and records
# from the system default input, so a call needs the defaults pointed at
# BlackHole for its duration (then restored).

HS_CLI = "/Applications/Hammerspoon.app/Contents/Frameworks/hs/hs"


def _hs_cli_path() -> str | None:
    import shutil as _sh
    if _sh.which("hs"):
        return _sh.which("hs")
    return HS_CLI if Path(HS_CLI).exists() else None


def _hs(code: str, timeout: float = 10.0) -> str | None:
    hs = _hs_cli_path()
    if not hs:
        return None
    try:
        proc = subprocess.run([hs, "-c", code], capture_output=True, text=True, timeout=timeout)
    except Exception:
        return None
    lines = [ln.strip() for ln in proc.stdout.splitlines()
             if ln.strip() and not ln.startswith("-- Loading extension")]
    return lines[-1] if lines else None


def get_default_devices() -> tuple[str | None, str | None]:
    """(default input name, default output name) — macOS only, via Hammerspoon."""
    out = _hs('local i = hs.audiodevice.defaultInputDevice(); local o = hs.audiodevice.defaultOutputDevice(); '
              'return (i and i:name() or "") .. "|" .. (o and o:name() or "")')
    if not out or "|" not in out:
        return (None, None)
    a, _, b = out.partition("|")
    return (a or None, b or None)


def set_default_devices(input_name: str | None = None, output_name: str | None = None) -> bool:
    """Point the macOS default input/output at devices by (substring) name."""
    parts = []
    if input_name:
        parts.append(f'local d = nil; for _, x in ipairs(hs.audiodevice.allInputDevices()) do '
                     f'if x:name():lower():find("{input_name.lower()}", 1, true) then d = x break end end; '
                     f'if d then d:setDefaultInputDevice() end')
    if output_name:
        parts.append(f'local d = nil; for _, x in ipairs(hs.audiodevice.allOutputDevices()) do '
                     f'if x:name():lower():find("{output_name.lower()}", 1, true) then d = x break end end; '
                     f'if d then d:setDefaultOutputDevice() end')
    if not parts:
        return False
    return _hs(" ".join(parts) + ' return "ok"') == "ok"
