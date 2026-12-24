"""Audio I/O: a tiny interface plus two backends.

- ``SoundDeviceIO``  — real devices through PortAudio (BlackHole 2ch in production).
- ``FileIO``         — scripted caller audio for offline tests / demos.

Everything is float32 mono. Caller audio is read at ``in_rate`` (16 kHz); bot
speech is written at ``out_rate`` (24 kHz, what edge-tts produces natively).
"""
from __future__ import annotations

import io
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


class SoundDeviceIO(AudioIO):
    """Real audio devices via python-sounddevice (PortAudio)."""

    def __init__(self, input_device: str, output_device: str, in_rate: int = 16000,
                 out_rate: int = 24000, block_ms: int = 30):
        self.input_device = input_device
        self.output_device = output_device
        self.in_rate = in_rate
        self.out_rate = out_rate
        self.block_ms = block_ms
        self._in = None
        self._out = None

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
        self._in = sd.InputStream(device=in_idx, channels=1, samplerate=self.in_rate,
                                  dtype="float32", blocksize=int(self.in_rate * self.block_ms / 1000))
        self._out = sd.OutputStream(device=out_idx, channels=1, samplerate=self.out_rate,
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
        data, _overflowed = self._in.read(frames)
        return np.asarray(data[:, 0], dtype=np.float32)

    def write(self, samples: np.ndarray) -> None:
        arr = np.asarray(samples, dtype=np.float32).reshape(-1, 1)
        if len(arr):
            self._out.write(arr)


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
