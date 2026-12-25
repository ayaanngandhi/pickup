#!/usr/bin/env python3
"""Standalone TTS worker executed under `tts.worker_python` (e.g. ~/tts-eval/venv/bin/python).

Kept dependency-free from the `pickup` package itself so heavy MLX / PyTorch /
ONNX stacks stay isolated in `~/tts-eval/venv` and never pollute `pickup/.venv`.

Modes:
  --check <backend>   Verify required imports without loading weights (prints JSON).
  --backend <id> --text <text> --out <wav>   One-shot synthesis.
  --serve --backend <id>                     Persistent JSON-lines stdin/stdout server.
"""
from __future__ import annotations

import argparse
import contextlib
import importlib.util
import json
import os
import re
import sys
import wave
from pathlib import Path

import numpy as np

_DEVANAGARI = re.compile(r"[\u0900-\u097F]")

DEFAULT_REF_CHATTERBOX = os.path.expanduser(os.environ.get("PICKUP_TTS_REF_CHATTERBOX", ""))
DEFAULT_REF_F5 = os.path.expanduser(os.environ.get("PICKUP_TTS_REF_F5", ""))
DEFAULT_REF_F5_TEXT = "हाँ बिल्कुल, मैं अभी कॉल करता हूँ। आप बताइए, क्या कहना है?"


def _has_devanagari(text: str) -> bool:
    return bool(_DEVANAGARI.search(text or ""))


def _resample(samples: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    samples = np.asarray(samples, dtype=np.float32).reshape(-1)
    if src_rate == dst_rate or samples.size == 0:
        return samples
    n = int(round(samples.size * dst_rate / float(src_rate)))
    if n <= 1:
        return samples[:1].astype(np.float32)
    x_old = np.arange(samples.size, dtype=np.float64)
    x_new = np.linspace(0.0, samples.size - 1, n, dtype=np.float64)
    return np.interp(x_new, x_old, samples).astype(np.float32)


def _write_wav(path: str | Path, samples: np.ndarray, rate: int) -> None:
    arr = np.clip(np.asarray(samples, dtype=np.float32).reshape(-1), -1.0, 1.0)
    pcm = (arr * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(rate))
        wf.writeframes(pcm.tobytes())


def _check_backend(backend: str, ref_audio: str = "") -> dict:
    reqs = {
        "kokoro": ["mlx_audio", "espeakng_loader", "phonemizer"],
        "kitten": ["kittenml"],
        "chatterbox": ["mlx_audio"],
        "f5": ["f5_tts", "torch", "torchaudio", "soundfile"],
    }
    if backend not in reqs:
        return {"ok": False, "reason": f"unknown worker backend: {backend}"}
    missing = [m for m in reqs[backend] if importlib.util.find_spec(m) is None]
    if missing:
        return {"ok": False, "reason": f"missing packages: {', '.join(missing)}"}
    if backend == "chatterbox":
        ref = os.path.expanduser(ref_audio) if ref_audio else DEFAULT_REF_CHATTERBOX
        if not os.path.exists(ref):
            return {"ok": False, "reason": f"missing ref_audio: {ref}"}
    if backend == "f5":
        ref = os.path.expanduser(ref_audio) if ref_audio else DEFAULT_REF_F5
        if not os.path.exists(ref):
            return {"ok": False, "reason": f"missing ref_audio: {ref}"}
    return {"ok": True, "reason": "ready"}


class _KokoroEngine:
    def __init__(self) -> None:
        import espeakng_loader
        from phonemizer.backend.espeak.wrapper import EspeakWrapper

        EspeakWrapper.set_library(espeakng_loader.get_library_path())
        os.environ["PHONEMIZER_ESPEAK_LIBRARY"] = espeakng_loader.get_library_path()
        os.environ["ESPEAK_DATA_PATH"] = espeakng_loader.get_data_path()

        from mlx_audio.tts.utils import load_model

        self.model = load_model("mlx-community/Kokoro-82M-bf16")
        self.sample_rate = int(getattr(self.model, "sample_rate", 24000) or 24000)

    def synthesize(self, text: str, voice: str, voice_hi: str) -> tuple[np.ndarray, int]:
        if _has_devanagari(text):
            v = voice_hi or "hf_alpha"
            lang = "h"
        else:
            v = voice or "af_heart"
            lang = "a"
        chunks: list[np.ndarray] = []
        sr = self.sample_rate
        for res in self.model.generate(text=text, voice=v, speed=1.0, lang_code=lang):
            chunks.append(np.asarray(res.audio, dtype=np.float32).squeeze())
            if hasattr(res, "sample_rate") and res.sample_rate:
                sr = int(res.sample_rate)
        if not chunks:
            return np.zeros(0, dtype=np.float32), sr
        audio = np.concatenate(chunks) if len(chunks) > 1 else chunks[0]
        return audio.astype(np.float32), sr


class _KittenEngine:
    def __init__(self) -> None:
        from kittenml import KittenTTS

        self.model = KittenTTS("KittenML/kitten-tts-2-mini")
        self.sample_rate = int(getattr(self.model, "sample_rate", 24000) or 24000)

    def synthesize(self, text: str, voice: str, voice_hi: str) -> tuple[np.ndarray, int]:
        if _has_devanagari(text):
            v = voice_hi or "Priya"
            lang = "hi"
        else:
            v = voice or "Eleanor"
            lang = "en"
        audio = self.model.generate(text, voice=v, language=lang, speed=1.0)
        return np.asarray(audio, dtype=np.float32).squeeze(), self.sample_rate


class _ChatterboxEngine:
    def __init__(self, ref_audio: str = "") -> None:
        from mlx_audio.tts.utils import load_model

        self.ref_audio = os.path.expanduser(ref_audio) if ref_audio else DEFAULT_REF_CHATTERBOX
        self.model = load_model("mlx-community/chatterbox-multilingual-v3")
        self.sample_rate = int(getattr(self.model, "sample_rate", 24000) or 24000)

    def synthesize(self, text: str, voice: str, voice_hi: str) -> tuple[np.ndarray, int]:
        lang = "hi" if _has_devanagari(text) else "en"
        kwargs = {"text": text, "lang_code": lang, "verbose": False}
        if self.ref_audio and os.path.exists(self.ref_audio):
            kwargs["ref_audio"] = self.ref_audio
        chunks: list[np.ndarray] = []
        sr = self.sample_rate
        for res in self.model.generate(**kwargs):
            chunks.append(np.asarray(res.audio, dtype=np.float32).squeeze())
            if hasattr(res, "sample_rate") and res.sample_rate:
                sr = int(res.sample_rate)
        if not chunks:
            return np.zeros(0, dtype=np.float32), sr
        audio = np.concatenate(chunks) if len(chunks) > 1 else chunks[0]
        return audio.astype(np.float32), sr


class _F5HindiEngine:
    def __init__(self, ref_audio: str = "") -> None:
        import soundfile as sf
        import torch
        import torchaudio

        def _sf_load(uri, *args, **kwargs):
            data, sr = sf.read(uri, dtype="float32", always_2d=True)
            return torch.from_numpy(data.T.copy()), sr

        torchaudio.load = _sf_load

        from f5_tts.api import F5TTS
        from huggingface_hub import hf_hub_download

        repo = "SPRINGLab/F5-Hindi-24KHz"
        ckpt_path = hf_hub_download(repo, "model_2500000.safetensors")
        vocab_path = hf_hub_download(repo, "vocab.txt")
        device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.model = F5TTS(
            model="F5TTS_Small",
            ckpt_file=ckpt_path,
            vocab_file=vocab_path,
            device=device,
        )
        self.ref_file = os.path.expanduser(ref_audio) if ref_audio else DEFAULT_REF_F5
        self.ref_text = DEFAULT_REF_F5_TEXT

    def synthesize(self, text: str, voice: str, voice_hi: str) -> tuple[np.ndarray, int]:
        if not _has_devanagari(text):
            raise RuntimeError(
                "f5 backend (SPRINGLab/F5-Hindi-24KHz) is Hindi-only (no Latin vocabulary); "
                "pass Devanagari text or switch to kokoro/kitten/edge for English."
            )
        if not os.path.exists(self.ref_file):
            raise RuntimeError(f"f5 ref_audio not found: {self.ref_file}")
        wav, sr, _ = self.model.infer(
            ref_file=self.ref_file,
            ref_text=self.ref_text,
            gen_text=text,
            file_wave=None,
        )
        return np.asarray(wav, dtype=np.float32).squeeze(), int(sr)


def _load_engine(backend: str, ref_audio: str = ""):
    # Redirect library stdout chatter to stderr so JSON stdout stays clean.
    with contextlib.redirect_stdout(sys.stderr):
        if backend == "kokoro":
            return _KokoroEngine()
        if backend == "kitten":
            return _KittenEngine()
        if backend == "chatterbox":
            return _ChatterboxEngine(ref_audio=ref_audio)
        if backend == "f5":
            return _F5HindiEngine(ref_audio=ref_audio)
    raise ValueError(f"unsupported worker backend: {backend!r}")


def _synth_to_file(engine, text: str, out_path: str, voice: str, voice_hi: str, out_rate: int) -> dict:
    with contextlib.redirect_stdout(sys.stderr):
        audio, sr = engine.synthesize(text, voice=voice, voice_hi=voice_hi)
    audio = _resample(audio, sr, out_rate)
    _write_wav(out_path, audio, out_rate)
    return {"ok": True, "out": out_path, "sample_rate": int(out_rate), "samples": int(audio.size)}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="pickup isolated TTS worker")
    p.add_argument("--check", help="check availability of a backend without loading weights")
    p.add_argument("--backend", help="backend id: kokoro | kitten | chatterbox | f5")
    p.add_argument("--serve", action="store_true", help="persistent JSON-lines mode")
    p.add_argument("--text", default="")
    p.add_argument("--out", default="")
    p.add_argument("--voice", default="")
    p.add_argument("--voice-hi", default="")
    p.add_argument("--out-rate", type=int, default=24000)
    p.add_argument("--ref-audio", default="")
    args = p.parse_args(argv)

    if args.check:
        res = _check_backend(args.check, ref_audio=args.ref_audio)
        print(json.dumps(res), flush=True)
        return 0 if res["ok"] else 1

    if not args.backend:
        print(json.dumps({"ok": False, "error": "--backend is required"}), flush=True)
        return 2

    try:
        engine = _load_engine(args.backend, ref_audio=args.ref_audio)
    except Exception as exc:
        print(json.dumps({"ok": False, "error": str(exc)}), flush=True)
        return 1

    if args.serve:
        print(json.dumps({"ok": True, "ready": True, "backend": args.backend}), flush=True)
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
                if req.get("cmd") == "quit":
                    break
                res = _synth_to_file(
                    engine,
                    text=req.get("text", ""),
                    out_path=req["out"],
                    voice=req.get("voice", args.voice),
                    voice_hi=req.get("voice_hi", args.voice_hi),
                    out_rate=int(req.get("out_rate", args.out_rate)),
                )
            except Exception as exc:
                res = {"ok": False, "error": str(exc)}
            print(json.dumps(res), flush=True)
        return 0

    if not args.out:
        print(json.dumps({"ok": False, "error": "--out is required in one-shot mode"}), flush=True)
        return 2
    try:
        res = _synth_to_file(
            engine,
            text=args.text,
            out_path=args.out,
            voice=args.voice,
            voice_hi=args.voice_hi,
            out_rate=args.out_rate,
        )
        print(json.dumps(res), flush=True)
        return 0
    except Exception as exc:
        print(json.dumps({"ok": False, "error": str(exc)}), flush=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
