"""CallSession — the orchestrator: dial -> greeting -> listen/think/speak -> hang up.

Everything is injected (audio, stt, llm, tts, dialer) so the whole loop runs
offline in tests with FileIO + stubs, and on real devices on the MacBook.
"""
from __future__ import annotations

import logging
import re
import sys
import threading
import time
from dataclasses import dataclass, field

import numpy as np

from .audio import AudioIO, FileIO, SoundDeviceIO
from .config import Config
from .llm import ChatLlm, EchoLlm, Llm
from .stt import GroqStt, ScriptedStt, Stt
from .telephony import Dialer, MacDialer, MockDialer
from .tts import EdgeTts, SilentTts, Tts
from .vad import Listener

log = logging.getLogger("pickup")
_TIMER_RE = re.compile(r"\d\d:\d\d")


@dataclass
class Turn:
    caller: str
    bot: str


@dataclass
class CallResult:
    turns: list[Turn] = field(default_factory=list)
    duration_s: float = 0.0
    end_reason: str = "unknown"


def build_audio(cfg: Config, *, caller_audio: np.ndarray | None = None) -> AudioIO:
    a = cfg.audio
    if a.backend == "file":
        return FileIO(caller_audio, in_rate=a.in_rate, out_rate=a.out_rate)
    if a.backend == "null":
        return FileIO(None, in_rate=a.in_rate, out_rate=a.out_rate)
    if a.backend in ("blackhole", "sounddevice"):
        return SoundDeviceIO(a.input_device, a.output_device, a.in_rate, a.out_rate, a.block_ms,
                             getattr(a, "hw_rate", 48000))
    raise ValueError(f"unknown audio backend: {a.backend!r}")


def build_stt(cfg: Config, *, scripted: list[str] | None = None) -> Stt:
    if cfg.stt.backend == "scripted":
        return ScriptedStt(scripted or [])
    if cfg.stt.backend == "groq":
        import os
        return GroqStt(os.environ.get(cfg.stt.api_key_env, ""), cfg.stt.model,
                       cfg.stt.language, cfg.stt.prompt)
    raise ValueError(f"unknown stt backend: {cfg.stt.backend!r}")


def build_llm(cfg: Config) -> Llm:
    import os
    if cfg.llm.backend == "echo":
        return EchoLlm()
    if cfg.llm.backend == "openai_compat":
        return ChatLlm(cfg.llm.base_url, os.environ.get(cfg.llm.api_key_env, ""), cfg.llm.model,
                       cfg.llm.system, cfg.llm.temperature, cfg.llm.max_history,
                       headers=cfg.llm.headers)
    raise ValueError(f"unknown llm backend: {cfg.llm.backend!r}")


def build_tts(cfg: Config) -> Tts:
    if cfg.tts.backend == "silent":
        return SilentTts(cfg.audio.out_rate)
    if cfg.tts.backend == "edge":
        return EdgeTts(cfg.tts.voice, cfg.tts.rate, cfg.audio.out_rate)
    raise ValueError(f"unknown tts backend: {cfg.tts.backend!r}")


class CallSession:
    def __init__(self, cfg: Config, *, audio: AudioIO | None = None, stt: Stt | None = None,
                 llm: Llm | None = None, tts: Tts | None = None, dialer: Dialer | None = None,
                 on_turn=None):
        self.cfg = cfg
        self.audio = audio if audio is not None else build_audio(cfg)
        self.stt = stt if stt is not None else build_stt(cfg)
        self.llm = llm if llm is not None else build_llm(cfg)
        self.tts = tts if tts is not None else build_tts(cfg)
        self.dialer = dialer if dialer is not None else MacDialer()
        self.on_turn = on_turn
        self.listener = Listener(self.audio, cfg.vad)

    def say(self, text: str) -> None:
        """Speak a line and swallow our own BlackHole echo while it plays.

        BlackHole loops our write straight back into the input, so a drain thread
        discards capture **during** playback (we are talking anyway) and a short
        drain clears the tail. Then we go straight back to listening — we must not
        stay deaf after the last word, or the caller's reply is lost.
        """
        text = (text or "").strip()
        if not text:
            return
        try:
            samples = self.tts.synthesize(text)
        except Exception as exc:
            log.warning("tts failed: %s", exc)
            return
        if samples is None or not len(samples):
            return
        dur = len(samples) / float(self.audio.out_rate)
        stop = threading.Event()

        def _drain_loop():
            while not stop.is_set():
                try:
                    self.audio.drain(0.05)
                except Exception:
                    break
                time.sleep(0.01)

        worker = threading.Thread(target=_drain_loop, daemon=True)
        worker.start()
        t0 = time.monotonic()
        try:
            self.audio.write(samples)
            left = dur - (time.monotonic() - t0)
            if left > 0:
                time.sleep(left + 0.05)
        finally:
            stop.set()
            worker.join(timeout=1.0)
        try:
            self.audio.drain(0.35)  # trailing echo of the last word
        except Exception:
            pass

    def _wait_for_answer(self, poll_fn=None, poll_interval: float = 0.5) -> bool:
        """Poll Phone.app state until the mm:ss call timer appears, or until answer_timeout_s."""
        timeout_s = getattr(self.cfg.call, "answer_timeout_s", 45.0)
        if timeout_s <= 0:
            return False
        if poll_fn is None:
            from .incoming import phone_state
            poll_fn = phone_state
        t0 = time.monotonic()
        deadline = t0 + timeout_s
        while time.monotonic() < deadline:
            state, detail = poll_fn()
            if state == "active" and _TIMER_RE.search(detail or ""):
                log.info("answered after %.1fs", time.monotonic() - t0)
                return True
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            time.sleep(min(poll_interval, remaining))
        log.warning("call not answered within %.0fs; continuing", timeout_s)
        return False

    def run(self, number: str | None = None, greeting: str | None = None) -> CallResult:
        """Place the call (if a number is given) and run the conversation loop."""
        result = CallResult()
        greeting = self.cfg.call.greeting if greeting is None else greeting
        started = time.monotonic()
        prev_defaults = None
        dialed = False
        try:
            if number and sys.platform == "darwin" and isinstance(self.audio, SoundDeviceIO) \
                    and getattr(self.cfg.audio, "route_system_default", True):
                from .audio import get_default_devices, set_default_devices
                prev_defaults = get_default_devices()
                # Phone.app's default input (mic) receives the bot's output_device (TTS),
                # and Phone.app's default output (speaker) feeds the bot's input_device (STT).
                set_default_devices(self.cfg.audio.output_device, self.cfg.audio.input_device)
            if number:
                self.dialer.dial(number)
                dialed = True
                if sys.platform == "darwin" and isinstance(self.audio, SoundDeviceIO) \
                        and isinstance(self.dialer, MacDialer):
                    self._wait_for_answer()
            self.audio.start()
            if greeting:
                log.info("bot: %s", greeting)
                self.say(greeting)
            while True:
                elapsed = time.monotonic() - started
                remaining = self.cfg.call.max_seconds - elapsed
                if remaining <= 0:
                    result.end_reason = "max_duration"
                    break
                wait_s = min(self.cfg.call.listen_timeout_s, remaining,
                             self.cfg.call.idle_hangup_s)
                utterance = self.listener.listen(timeout_s=wait_s)
                if utterance is None:
                    result.end_reason = "idle" if time.monotonic() - started < self.cfg.call.max_seconds else "max_duration"
                    break
                try:
                    text = self.stt.transcribe(utterance, self.audio.in_rate)
                except Exception as exc:
                    log.warning("stt failed: %s", exc)
                    continue
                if not text:
                    continue
                log.info("caller: %s", text)
                try:
                    reply = self.llm.reply(text)
                except Exception as exc:
                    log.warning("llm failed: %s", exc)
                    reply = "Sorry, could you say that again?"
                log.info("bot: %s", reply)
                turn = Turn(caller=text, bot=reply)
                result.turns.append(turn)
                if self.on_turn:
                    try:
                        self.on_turn(turn)
                    except Exception:
                        pass
                self.say(reply)
        finally:
            try:
                if dialed:
                    self.dialer.hangup()
            except Exception:
                pass
            try:
                self.audio.close()
            except Exception:
                pass
            result.duration_s = time.monotonic() - started
            if prev_defaults and any(prev_defaults):
                try:
                    from .audio import set_default_devices
                    set_default_devices(prev_defaults[0], prev_defaults[1])
                except Exception:
                    pass
        return result
