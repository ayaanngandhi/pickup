"""Text-to-speech: edge-tts (Microsoft voices) -> float32 mono at out_rate.

edge-tts returns MP3. On macOS we decode it with the built-in ``afconvert``
(no extra dependency); elsewhere ``av`` (PyAV) is tried if installed.
"""
from __future__ import annotations

import asyncio
import io
import json
import logging
import os
import re
import shutil
import subprocess
import tempfile
import time
import wave
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

log = logging.getLogger("pickup")


class TtsError(RuntimeError):
    pass


class Tts(ABC):
    out_rate: int

    @abstractmethod
    def synthesize(self, text: str) -> np.ndarray:
        """Return float32 mono samples at ``self.out_rate``."""

    def close(self) -> None:
        return None


_DEVANAGARI = re.compile(r"[\u0900-\u097F]")
WORKER_SCRIPT = Path(__file__).resolve().with_name("tts_worker.py")


@dataclass(frozen=True)
class TtsBackendSpec:
    id: str
    label: str
    kind: str  # "tts" | "live"
    default_voice: str = ""
    default_voice_hi: str = ""
    requires_worker: bool = False
    requires_env: str = ""
    wired: bool = True
    notes: str = ""


TTS_SPECS: dict[str, TtsBackendSpec] = {
    "edge": TtsBackendSpec(
        id="edge",
        label="Edge TTS",
        kind="tts",
        default_voice="en-IN-PrabhatNeural",
        default_voice_hi="hi-IN-MadhurNeural",
        requires_worker=False,
        wired=True,
        notes="Microsoft cloud neural TTS (current default).",
    ),
    "kokoro": TtsBackendSpec(
        id="kokoro",
        label="Kokoro-82M",
        kind="tts",
        default_voice="af_heart",
        default_voice_hi="hf_alpha",
        requires_worker=True,
        wired=True,
        notes="Local MLX Kokoro-82M-bf16 (en=af_heart, hi=hf_alpha).",
    ),
    "kitten": TtsBackendSpec(
        id="kitten",
        label="KittenTTS 2 Mini",
        kind="tts",
        default_voice="Eleanor",
        default_voice_hi="Priya",
        requires_worker=True,
        wired=True,
        notes="Local CPU ONNX kitten-tts-2-mini (en=Eleanor, hi=Priya).",
    ),
    "chatterbox": TtsBackendSpec(
        id="chatterbox",
        label="Chatterbox",
        kind="tts",
        default_voice="en",
        default_voice_hi="hi",
        requires_worker=True,
        wired=True,
        notes="Local MLX Chatterbox Multilingual (natural rhythm, slow on M1).",
    ),
    "f5": TtsBackendSpec(
        id="f5",
        label="F5-TTS Hindi",
        kind="tts",
        default_voice="",
        default_voice_hi="hi",
        requires_worker=True,
        wired=True,
        notes="Local MPS SPRINGLab/F5-Hindi-24KHz (Hindi-only; English fails).",
    ),
    "gemini_live_1": TtsBackendSpec(
        id="gemini_live_1",
        label="Gemini Live 1",
        kind="live",
        default_voice="Jori",
        requires_env="GEMINI_API_KEY",
        wired=True,
        notes="Google Gemini Live API (BidiGenerateContent S2S, models/gemini-live-1).",
    ),
    "gemini_live_duplex_1": TtsBackendSpec(
        id="gemini_live_duplex_1",
        label="Gemini Live Duplex 1",
        kind="live",
        default_voice="Jori",
        requires_env="GEMINI_API_KEY",
        wired=True,
        notes="Google Live Interactions API full-duplex S2S (gemini-live-duplex-1).",
    ),
}


class EdgeTts(Tts):
    def __init__(self, voice: str = "en-IN-PrabhatNeural", rate: str = "+0%",
                 out_rate: int = 24000, timeout: float = 30.0, voice_hi: str = ""):
        self.voice = voice
        self.voice_hi = voice_hi
        self.rate = rate
        self.out_rate = out_rate
        self.timeout = timeout

    def _voice_for(self, text: str) -> str:
        """Use the Hindi voice whenever the text contains Devanagari."""
        if self.voice_hi and _DEVANAGARI.search(text):
            return self.voice_hi
        return self.voice

    async def _synth(self, text: str, voice: str) -> bytes:
        try:
            import edge_tts
        except Exception as exc:  # pragma: no cover
            raise TtsError(f"edge-tts not installed: {exc}") from exc
        comm = edge_tts.Communicate(text, voice, rate=self.rate)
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
        voice = self._voice_for(text)
        for attempt in range(3):
            try:
                mp3 = asyncio.run(asyncio.wait_for(self._synth(text, voice), timeout=self.timeout))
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


def _read_wav_mono_f32(path: str | Path, target_rate: int) -> np.ndarray:
    with wave.open(str(path), "rb") as wf:
        raw = wf.readframes(wf.getnframes())
        actual_rate = wf.getframerate()
    samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if actual_rate != target_rate and samples.size:
        n = int(round(samples.size * target_rate / actual_rate))
        samples = np.interp(np.linspace(0, samples.size - 1, n), np.arange(samples.size), samples)
    return samples.astype(np.float32)


class WorkerTts(Tts):
    """Runs heavy local TTS backends in an isolated venv via `pickup/tts_worker.py`."""

    backend_id: str = ""
    default_voice: str = ""
    default_voice_hi: str = ""

    def __init__(self, voice: str = "", voice_hi: str = "", out_rate: int = 24000,
                 worker_python: str = "",
                 ref_audio: str = "", timeout: float = 120.0):
        self.voice = voice or self.default_voice
        self.voice_hi = voice_hi or self.default_voice_hi
        self.out_rate = out_rate
        self.worker_python = os.path.expanduser(worker_python) if worker_python else ""
        self.ref_audio = os.path.expanduser(ref_audio) if ref_audio else ""
        self.timeout = timeout
        self._proc: subprocess.Popen[str] | None = None

    def _ensure_worker(self) -> subprocess.Popen[str]:
        if not os.path.exists(self.worker_python):
            raise TtsError(
                f"{self.backend_id} unavailable: worker_python not found at {self.worker_python}"
            )
        if self._proc is not None and self._proc.poll() is None:
            return self._proc
        cmd = [
            self.worker_python, str(WORKER_SCRIPT),
            "--serve", "--backend", self.backend_id,
            "--voice", self.voice,
            "--voice-hi", self.voice_hi,
            "--out-rate", str(self.out_rate),
        ]
        if self.ref_audio:
            cmd += ["--ref-audio", self.ref_audio]
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        ready_line = proc.stdout.readline()
        if not ready_line:
            err = (proc.stderr.read() if proc.stderr else "").strip()[:400]
            proc.wait(timeout=5)
            raise TtsError(f"{self.backend_id} worker failed to start: {err or 'no output'}")
        try:
            info = json.loads(ready_line)
        except json.JSONDecodeError as exc:
            raise TtsError(f"{self.backend_id} worker bad handshake: {ready_line[:200]}") from exc
        if not info.get("ok"):
            proc.terminate()
            raise TtsError(f"{self.backend_id} worker error: {info.get('error', 'unknown')}")
        self._proc = proc
        return proc

    def synthesize(self, text: str) -> np.ndarray:
        text = (text or "").strip()
        if not text:
            return np.zeros(0, dtype=np.float32)
        proc = self._ensure_worker()
        assert proc.stdin is not None and proc.stdout is not None
        with tempfile.TemporaryDirectory(prefix=f"pickup-{self.backend_id}-") as tmp:
            out_wav = os.path.join(tmp, "out.wav")
            req = {
                "text": text,
                "out": out_wav,
                "voice": self.voice,
                "voice_hi": self.voice_hi,
                "out_rate": self.out_rate,
            }
            try:
                proc.stdin.write(json.dumps(req) + "\n")
                proc.stdin.flush()
                line = proc.stdout.readline()
            except Exception as exc:
                self.close()
                raise TtsError(f"{self.backend_id} worker IO failed: {exc}") from exc
            if not line:
                err = (proc.stderr.read() if proc.stderr else "").strip()[:400]
                self.close()
                raise TtsError(f"{self.backend_id} worker exited: {err or 'eof'}")
            try:
                resp = json.loads(line)
            except json.JSONDecodeError as exc:
                self.close()
                raise TtsError(f"{self.backend_id} worker invalid JSON: {line[:200]}") from exc
            if not resp.get("ok"):
                raise TtsError(f"{self.backend_id} synthesis failed: {resp.get('error', 'unknown')}")
            return _read_wav_mono_f32(out_wav, self.out_rate)

    def close(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        try:
            if proc.poll() is None and proc.stdin is not None:
                proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
                proc.stdin.flush()
                proc.wait(timeout=3)
        except Exception:
            try:
                proc.terminate()
                proc.wait(timeout=2)
            except Exception:
                proc.kill()


class KokoroTts(WorkerTts):
    backend_id = "kokoro"
    default_voice = "af_heart"
    default_voice_hi = "hf_alpha"


class KittenTts(WorkerTts):
    backend_id = "kitten"
    default_voice = "Eleanor"
    default_voice_hi = "Priya"


class ChatterboxTts(WorkerTts):
    backend_id = "chatterbox"
    default_voice = "en"
    default_voice_hi = "hi"


class F5HindiTts(WorkerTts):
    backend_id = "f5"
    default_voice = ""
    default_voice_hi = "hi"


class UnavailableLiveTts(Tts):
    """Placeholder for live/duplex S2S backends that require a missing key or aren't wired yet."""

    spec_id: str = ""

    def __init__(self, out_rate: int = 24000, spec_id: str = ""):
        self.out_rate = out_rate
        if spec_id:
            self.spec_id = spec_id

    def synthesize(self, text: str) -> np.ndarray:
        spec = TTS_SPECS.get(self.spec_id)
        label = spec.label if spec else self.spec_id
        env_name = spec.requires_env if spec else "GEMINI_API_KEY"
        if env_name == "GEMINI_API_KEY":
            from .keys import KeyRing
            avail, reason = KeyRing().availability("gemini")
            if not avail:
                msg = f"{label} unavailable: missing {env_name}" if "needs " in reason else f"{label} unavailable: {reason}"
            else:
                msg = f"{label} is a live speech-to-speech call mode (use `pickup call`, not one-shot TTS)"
        else:
            has_key = bool(os.environ.get(env_name, "").strip()) if env_name else True
            if not has_key:
                msg = f"{label} unavailable: missing {env_name}"
            else:
                msg = f"{label} is a live speech-to-speech call mode (use `pickup call`, not one-shot TTS)"
        log.error("%s", msg)
        raise TtsError(msg)


class GeminiLive1Tts(UnavailableLiveTts):
    spec_id = "gemini_live_1"


class GeminiLiveDuplex1Tts(UnavailableLiveTts):
    spec_id = "gemini_live_duplex_1"


TTS_BACKENDS: dict[str, type[Tts]] = {
    "edge": EdgeTts,
    "kokoro": KokoroTts,
    "kitten": KittenTts,
    "chatterbox": ChatterboxTts,
    "f5": F5HindiTts,
    "silent": SilentTts,
    "gemini_live_1": GeminiLive1Tts,
    "gemini_live_duplex_1": GeminiLiveDuplex1Tts,
}


def check_tts_backend(backend_id: str, worker_python: str = "",
                      ref_audio: str = "") -> tuple[bool, str]:
    """Check whether a TTS/Live backend is available on this machine (offline, no model load)."""
    if backend_id == "silent":
        return True, "ready"
    spec = TTS_SPECS.get(backend_id)
    if spec is None:
        return False, f"unknown backend: {backend_id}"
    if spec.requires_env:
        if spec.requires_env == "GEMINI_API_KEY":
            from .keys import KeyRing
            avail_key, key_reason = KeyRing().availability("gemini")
            if not spec.wired:
                if not avail_key:
                    return False, f"{key_reason} / not wired yet"
                return False, "not wired yet"
            if not avail_key:
                return False, key_reason
        else:
            has_key = bool(os.environ.get(spec.requires_env, "").strip())
            if not spec.wired:
                if not has_key:
                    return False, f"needs {spec.requires_env} / not wired yet"
                return False, "not wired yet"
            if not has_key:
                return False, f"needs {spec.requires_env}"
    if backend_id == "edge":
        try:
            import importlib.util
            if importlib.util.find_spec("edge_tts") is None:
                return False, "edge-tts not installed"
            if not shutil.which("afconvert") and importlib.util.find_spec("av") is None:
                return False, "no mp3 decoder (need afconvert or av)"
            return True, "ready"
        except Exception as exc:
            return False, str(exc)
    if spec.requires_worker:
        if not (worker_python or "").strip():
            return False, "worker_python not configured"
        py = os.path.expanduser(worker_python)
        if not os.path.exists(py):
            return False, f"worker python missing ({py})"
        cmd = [py, str(WORKER_SCRIPT), "--check", backend_id]
        if ref_audio:
            cmd += ["--ref-audio", os.path.expanduser(ref_audio)]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
            data = json.loads((proc.stdout or "").strip() or "{}")
            return bool(data.get("ok")), str(data.get("reason") or ("ready" if proc.returncode == 0 else "check failed"))
        except Exception as exc:
            return False, f"worker check failed: {exc}"
    return True, "ready"


def format_menu_label(spec: TtsBackendSpec, available: bool, reason: str) -> str:
    if available:
        return spec.label
    if spec.requires_env and "needs " in reason:
        return f"{spec.label} (needs key)"
    if "exhausted" in reason or "invalid" in reason:
        return f"{spec.label} ({reason})"
    if not spec.wired:
        return f"{spec.label} (not wired yet)"
    return f"{spec.label} (unavailable)"
