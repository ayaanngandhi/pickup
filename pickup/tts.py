"""Text-to-speech: edge-tts (Microsoft voices) -> float32 mono at out_rate.

edge-tts returns MP3. On macOS we decode it with the built-in ``afconvert``
(no extra dependency); elsewhere ``av`` (PyAV) is tried if installed.
"""
from __future__ import annotations

import asyncio
import io
import os
import shutil
import subprocess
import tempfile
import time
import wave
from abc import ABC, abstractmethod

import numpy as np


class TtsError(RuntimeError):
    pass


class Tts(ABC):
    out_rate: int

    @abstractmethod
    def synthesize(self, text: str) -> np.ndarray:
        """Return float32 mono samples at ``self.out_rate``."""


class EdgeTts(Tts):
    def __init__(self, voice: str = "en-IN-NeerjaNeural", rate: str = "+0%",
                 out_rate: int = 24000, timeout: float = 30.0):
        self.voice = voice
        self.rate = rate
        self.out_rate = out_rate
        self.timeout = timeout

    async def _synth(self, text: str) -> bytes:
        try:
            import edge_tts
        except Exception as exc:  # pragma: no cover
            raise TtsError(f"edge-tts not installed: {exc}") from exc
        comm = edge_tts.Communicate(text, self.voice, rate=self.rate)
        out = bytearray()
        async for chunk in comm.stream():
            if chunk.get("type") == "audio":
                out.extend(chunk["data"])
        if not out:
            raise TtsError("edge-tts returned no audio")
        return bytes(out)

    def synthesize(self, text: str) -> np.ndarray:
        text = (text or "").strip()
        if not text:
            return np.zeros(0, dtype=np.float32)
        last: Exception | None = None
        for attempt in range(3):
            try:
                mp3 = asyncio.run(asyncio.wait_for(self._synth(text), timeout=self.timeout))
                return decode_mp3(mp3, self.out_rate)
            except Exception as exc:  # edge-tts raises several classes (close 1006, timeout, ...)
                last = exc
                time.sleep(0.5 * (attempt + 1) ** 2)
        raise TtsError(f"edge-tts failed after 3 tries: {last}")


class SilentTts(Tts):
    """Test stub: returns a short quiet tone with duration proportional to the text."""

    def __init__(self, out_rate: int = 24000, ms_per_char: float = 1.0, amplitude: float = 0.01):
        self.out_rate = out_rate
        self.ms_per_char = ms_per_char
        self.amplitude = amplitude
        self.spoken: list[str] = []

    def synthesize(self, text: str) -> np.ndarray:
        self.spoken.append(text)
        n = int(self.out_rate * max(0.05, len(text) * self.ms_per_char / 1000.0))
        t = np.arange(n, dtype=np.float32) / self.out_rate
        return (self.amplitude * np.sin(2 * np.pi * 330 * t)).astype(np.float32)


def decode_mp3(data: bytes, rate: int) -> np.ndarray:
    """Decode MP3 bytes to float32 mono at ``rate``."""
    if shutil.which("afconvert"):
        return _decode_with_afconvert(data, rate)
    try:  # optional fallback when afconvert is not around (Linux dev boxes)
        import av  # type: ignore

        with av.open(io.BytesIO(data)) as container:
            resampler = av.AudioResampler(format="flt", layout="mono", rate=rate)
            chunks: list[np.ndarray] = []
            for frame in container.decode(audio=0):
                for out_frame in resampler.resample(frame):
                    chunks.append(out_frame.to_ndarray().reshape(-1).astype(np.float32))
            if chunks:
                return np.concatenate(chunks)
    except Exception:
        pass
    raise TtsError("no MP3 decoder available: need macOS afconvert or PyAV (pip install av)")


def _decode_with_afconvert(data: bytes, rate: int) -> np.ndarray:
    with tempfile.TemporaryDirectory(prefix="pickup-tts-") as tmp:
        mp3 = os.path.join(tmp, "in.mp3")
        wav = os.path.join(tmp, "out.wav")
        with open(mp3, "wb") as fh:
            fh.write(data)
        proc = subprocess.run(
            ["afconvert", "-f", "WAVE", "-d", f"LEI16@{rate}", "-c", "1", mp3, wav],
            capture_output=True, text=True,
        )
        if proc.returncode != 0 or not os.path.exists(wav):
            raise TtsError(f"afconvert failed: {proc.stderr.strip()[:200]}")
        with wave.open(wav, "rb") as wf:
            raw = wf.readframes(wf.getnframes())
            actual_rate = wf.getframerate()
        samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
        if actual_rate != rate and samples.size:
            # afconvert is asked for `rate`; if it gave something else, resample roughly
            n = int(round(samples.size * rate / actual_rate))
            samples = np.interp(np.linspace(0, samples.size - 1, n), np.arange(samples.size), samples)
        return samples.astype(np.float32)
