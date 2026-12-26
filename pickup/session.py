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

from pathlib import Path

import numpy as np

from .audio import AudioIO, FileIO, SoundDeviceIO
from .calllog import CallLogger, infer_ended_by
from .config import Config
from .live import LIVE_BACKEND_MODELS, GeminiLiveSession, resolve_toby_session_id
from .llm import (
    BRAIN_SPECS,
    NVIDIA_DEFAULT_API_KEY_ENV,
    NVIDIA_DEFAULT_BASE_URL,
    NVIDIA_DEFAULT_MODEL,
    ChatLlm,
    EchoLlm,
    Llm,
    LlmError,
)
from .stt import GroqStt, ScriptedStt, Stt
from .telephony import Dialer, MacDialer, MockDialer
from .tts import (
    TTS_BACKENDS,
    TTS_SPECS,
    EdgeTts,
    SilentTts,
    Tts,
    UnavailableLiveTts,
    WorkerTts,
)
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
    ended_by: str = ""
    log_dir: str = ""


def resolve_task_text(task: str = "", task_file: str = "") -> str:
    """Resolve inline task text or read task_file."""
    if (task or "").strip():
        return task.strip()
    tf = (task_file or "").strip()
    if tf:
        p = Path(tf).expanduser()
        return p.read_text(encoding="utf-8").strip()
    return ""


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
        from .keys import KeyRing, provider_for_env

        api_key_env = (cfg.stt.api_key_env or "GROQ_API_KEY").strip()
        ring = KeyRing(cfg.live.key_state_file or None)
        provider = provider_for_env(api_key_env) or "groq"
        if ring.has_pool(provider, extra_env=api_key_env):
            key = ring.next_key(provider, extra_env=api_key_env) or ""
            return GroqStt(key, cfg.stt.model, cfg.stt.language, cfg.stt.prompt,
                           key_ring=ring, key_provider=provider, api_key_env=api_key_env)
        return GroqStt(os.environ.get(api_key_env, ""), cfg.stt.model,
                       cfg.stt.language, cfg.stt.prompt)
    raise ValueError(f"unknown stt backend: {cfg.stt.backend!r}")


def build_llm(cfg: Config) -> Llm:
    import os
    from .keys import KeyRing, provider_for_env

    backend = cfg.llm.backend
    if backend == "echo":
        return EchoLlm()
    if backend == "openai_compat":
        api_key_env = (cfg.llm.api_key_env or "").strip()
        key_ring = None
        key_provider = ""
        api_key = ""
        if api_key_env:
            ring = KeyRing(cfg.live.key_state_file or None)
            prov = provider_for_env(api_key_env)
            if ring.has_pool(prov, extra_env=api_key_env):
                key_ring = ring
                key_provider = prov
                api_key = ring.next_key(prov, extra_env=api_key_env) or ""
            else:
                api_key = os.environ.get(api_key_env, "")
        return ChatLlm(cfg.llm.base_url, api_key,
                       cfg.llm.model, cfg.llm.system, cfg.llm.temperature, cfg.llm.max_history,
                       headers=cfg.llm.headers, session_id=cfg.llm.session_id,
                       model_options=cfg.llm.model_options, extra_body=cfg.llm.extra_body,
                       allow_empty_key=(not api_key_env),
                       key_ring=key_ring, key_provider=key_provider, api_key_env=api_key_env)
    if backend == "nvidia":
        base_url = cfg.llm.base_url if "nvidia.com" in (cfg.llm.base_url or "") else NVIDIA_DEFAULT_BASE_URL
        model = cfg.llm.model if (cfg.llm.model or "").startswith("nvidia/") else NVIDIA_DEFAULT_MODEL
        api_key_env = cfg.llm.api_key_env or NVIDIA_DEFAULT_API_KEY_ENV
        if api_key_env in ("HERMES_API_SERVER_KEY", "OPENCODE_GO_API_KEY", "OPENAI_API_KEY"):
            api_key_env = NVIDIA_DEFAULT_API_KEY_ENV
        extra_body = dict(cfg.llm.extra_body or {})
        extra_body.setdefault("chat_template_kwargs", {"enable_thinking": False})
        ring = KeyRing(cfg.live.key_state_file or None)
        prov = provider_for_env(api_key_env) or "nvidia"
        if ring.has_pool(prov, extra_env=api_key_env):
            api_key = ring.next_key(prov, extra_env=api_key_env) or ""
            return ChatLlm(base_url, api_key, model,
                           cfg.llm.system, cfg.llm.temperature, cfg.llm.max_history,
                           headers=cfg.llm.headers, session_id="",
                           model_options={}, extra_body=extra_body,
                           key_ring=ring, key_provider=prov, api_key_env=api_key_env)
        return ChatLlm(base_url, os.environ.get(api_key_env, ""), model,
                       cfg.llm.system, cfg.llm.temperature, cfg.llm.max_history,
                       headers=cfg.llm.headers, session_id="",
                       model_options={}, extra_body=extra_body)
    if backend in ("gemini_live_1", "gemini_live_duplex_1"):
        from .keys import KeyRing
        spec = BRAIN_SPECS[backend]
        avail, reason = KeyRing(cfg.live.key_state_file or None).availability("gemini")
        if not avail:
            if "needs " in reason:
                raise LlmError(f"{spec.label} unavailable: missing {spec.api_key_env}")
            raise LlmError(f"{spec.label} unavailable: {reason}")
        raise LlmError(f"{spec.label} is a live speech-to-speech call mode (runs via GeminiLiveSession)")
    raise ValueError(f"unknown llm backend: {backend!r}")


def live_backend_for(cfg: Config) -> str | None:
    """Return the active Gemini Live backend id if selected in tts or llm config."""
    if cfg.tts.backend in LIVE_BACKEND_MODELS:
        return cfg.tts.backend
    if cfg.llm.backend in LIVE_BACKEND_MODELS:
        return cfg.llm.backend
    return None


def build_tts(cfg: Config) -> Tts:
    backend = cfg.tts.backend
    cls = TTS_BACKENDS.get(backend)
    if cls is None:
        raise ValueError(f"unknown tts backend: {backend!r}")
    if cls is SilentTts:
        return SilentTts(cfg.audio.out_rate)
    if cls is EdgeTts:
        return EdgeTts(cfg.tts.voice, cfg.tts.rate, cfg.audio.out_rate,
                       voice_hi=cfg.tts.voice_hi)
    if issubclass(cls, WorkerTts):
        spec = TTS_SPECS.get(backend)
        voice = cfg.tts.voice or (spec.default_voice if spec else "")
        voice_hi = cfg.tts.voice_hi or (spec.default_voice_hi if spec else "")
        return cls(
            voice=voice,
            voice_hi=voice_hi,
            out_rate=cfg.audio.out_rate,
            worker_python=getattr(cfg.tts, "worker_python", ""),
            ref_audio=getattr(cfg.tts, "ref_audio", ""),
        )
    if issubclass(cls, UnavailableLiveTts):
        return cls(out_rate=cfg.audio.out_rate)
    return cls()


class CallSession:
    def __init__(self, cfg: Config, *, audio: AudioIO | None = None, stt: Stt | None = None,
                 llm: Llm | None = None, tts: Tts | None = None, dialer: Dialer | None = None,
                 on_turn=None, live_ws_factory=None, live_toby_fn=None, phone_state_fn=None,
                 wait_for_answer: bool | None = None):
        self.cfg = cfg
        self.audio = audio if audio is not None else build_audio(cfg)
        self.dialer = dialer if dialer is not None else MacDialer()
        self.on_turn = on_turn
        self.live_ws_factory = live_ws_factory
        self.live_toby_fn = live_toby_fn
        self.phone_state_fn = phone_state_fn
        self.wait_for_answer = wait_for_answer

        explicit_pipeline = (stt is not None) or (llm is not None) or (tts is not None)
        self.live_backend = None if explicit_pipeline else live_backend_for(cfg)

        if self.live_backend:
            self.stt = None
            self.llm = None
            self.tts = None
            self.listener = None
        else:
            self.stt = stt if stt is not None else build_stt(cfg)
            self.llm = llm if llm is not None else build_llm(cfg)
            self.tts = tts if tts is not None else build_tts(cfg)
            self.listener = Listener(self.audio, cfg.vad)
        self._last_tts_s: float = 0.0
        self._last_play_s: float = 0.0
        self._call_logger: CallLogger | None = None

    def say(self, text: str) -> None:
        """Speak a line and swallow our own BlackHole echo while it plays.

        BlackHole loops our write straight back into the input, so a drain thread
        discards capture **during** playback (we are talking anyway) and a short
        drain clears the tail. Then we go straight back to listening — we must not
        stay deaf after the last word, or the caller's reply is lost.
        """
        self._last_tts_s = 0.0
        self._last_play_s = 0.0
        text = (text or "").strip()
        if not text:
            return
        t_tts = time.monotonic()
        try:
            samples = self.tts.synthesize(text)
        except Exception as exc:
            self._last_tts_s = time.monotonic() - t_tts
            log.warning("tts failed: %s", exc)
            return
        self._last_tts_s = time.monotonic() - t_tts
        if samples is None or not len(samples):
            return
        if self._call_logger is not None:
            self._call_logger.add_bot_audio(samples, self.audio.out_rate)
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
        self._last_play_s = time.monotonic() - t0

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
        log.warning("call not answered within %.0fs", timeout_s)
        return False

    def run(
        self,
        number: str | None = None,
        greeting: str | None = None,
        *,
        task: str | None = None,
        session_id: str | None = None,
    ) -> CallResult:
        """Place the call (if a number is given) and run the conversation loop."""
        result = CallResult()
        greeting = self.cfg.call.greeting if greeting is None else greeting
        task_text = (
            task.strip()
            if task is not None
            else resolve_task_text(self.cfg.call.task, self.cfg.call.task_file)
        )
        eff_session_id = (
            resolve_toby_session_id(self.cfg, session_id or "")
            if self.live_backend
            else (session_id or self.cfg.call.session or self.cfg.llm.session_id or "").strip()
        )
        if self.live_backend:
            _proto, live_model = LIVE_BACKEND_MODELS[self.live_backend]
            call_backend = self.live_backend
            call_model = live_model
            call_voice = (
                (self.cfg.live.duplex_voice or "Rami")
                if _proto == "interactions"
                else (self.cfg.live.voice or "Rami")
            )
            call_mode = "live"
        else:
            call_backend = f"{self.cfg.stt.backend}+{self.cfg.llm.backend}+{self.cfg.tts.backend}"
            call_model = self.cfg.llm.model
            call_voice = self.cfg.tts.voice
            call_mode = "pipeline"

        if task_text and not self.live_backend and isinstance(self.llm, ChatLlm):
            briefing_block = f"\n\nCALL BRIEFING:\n{task_text}"
            if briefing_block not in (self.llm.system or ""):
                self.llm.system = (self.llm.system or "") + briefing_block

        call_logger: CallLogger | None = None
        self._call_logger = None
        started: float | None = None
        prev_defaults = None
        dialed = False
        extra_meta: dict[str, object] = {}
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
                should_wait = (
                    self.wait_for_answer
                    if self.wait_for_answer is not None
                    else (
                        sys.platform == "darwin"
                        and isinstance(self.audio, SoundDeviceIO)
                        and isinstance(self.dialer, MacDialer)
                    )
                )
                if should_wait:
                    answered = self._wait_for_answer(poll_fn=self.phone_state_fn)
                    if not answered:
                        log.info(
                            "call to %s was not answered; skipping voice model and call log",
                            number,
                        )
                        result.end_reason = "no_answer"
                        result.ended_by = "timeout"
                        return result

            # Recording window & voice model start only after pickup.
            started = time.monotonic()
            call_logger = CallLogger(
                self.cfg,
                number=number,
                mode=call_mode,
                backend=call_backend,
                model=call_model,
                voice=call_voice,
                task=task_text,
                session_id=eff_session_id,
            )
            self._call_logger = call_logger
            call_logger.start()

            self.audio.start()
            if self.live_backend:
                pstate_fn = self.phone_state_fn
                if pstate_fn is None and number and sys.platform == "darwin" \
                        and isinstance(self.dialer, MacDialer):
                    from .incoming import phone_state
                    pstate_fn = phone_state

                def _on_live_turn(lt):
                    t = Turn(caller=lt.caller, bot=lt.bot)
                    if self.on_turn:
                        self.on_turn(t)

                live = GeminiLiveSession(
                    self.cfg,
                    self.live_backend,
                    self.audio,
                    on_turn=_on_live_turn if self.on_turn else None,
                    phone_state_fn=pstate_fn,
                    toby_fn=self.live_toby_fn,
                    ws_factory=self.live_ws_factory,
                    task=task_text,
                    session_id=eff_session_id,
                    call_logger=call_logger,
                )
                lres = live.run(greeting=greeting, task=task_text)
                result.turns = [Turn(caller=t.caller, bot=t.bot) for t in lres.turns]
                result.end_reason = lres.end_reason
                result.ended_by = infer_ended_by(lres.end_reason, lres.ended_by)
                if lres.end_detail:
                    extra_meta["end_detail"] = lres.end_detail
                if lres.remote_hangup_detect_s is not None:
                    extra_meta["remote_hangup_detect_s"] = lres.remote_hangup_detect_s
                return result
            if greeting:
                log.info("bot: %s", greeting)
                call_logger.add_transcript("bot", greeting)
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
                call_logger.add_caller_audio(utterance, self.audio.in_rate)
                endpoint_s = self.listener.last_endpoint_s
                t_stt = time.monotonic()
                try:
                    text = self.stt.transcribe(utterance, self.audio.in_rate)
                except Exception as exc:
                    log.warning("stt failed: %s", exc)
                    continue
                stt_s = time.monotonic() - t_stt
                if not text:
                    continue
                log.info("caller: %s", text)
                call_logger.add_transcript("caller", text)
                t_llm = time.monotonic()
                try:
                    reply = self.llm.reply(text)
                except Exception as exc:
                    log.warning("llm failed: %s", exc)
                    reply = "Sorry, could you say that again?"
                llm_s = time.monotonic() - t_llm
                log.info("bot: %s", reply)
                call_logger.add_transcript("bot", reply)
                turn = Turn(caller=text, bot=reply)
                result.turns.append(turn)
                if self.on_turn:
                    try:
                        self.on_turn(turn)
                    except Exception:
                        pass
                self.say(reply)
                tts_s = self._last_tts_s
                total_s = endpoint_s + stt_s + llm_s + tts_s
                log.info("timing: endpoint=%.2fs stt=%.2fs llm=%.2fs tts=%.2fs total=%.2fs play=%.2fs",
                         endpoint_s, stt_s, llm_s, tts_s, total_s, self._last_play_s)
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
            try:
                if self.tts is not None:
                    self.tts.close()
            except Exception:
                pass
            result.duration_s = (time.monotonic() - started) if started is not None else 0.0
            result.ended_by = infer_ended_by(result.end_reason, result.ended_by)
            if call_logger is not None:
                try:
                    folder = call_logger.finish(
                        turns=result.turns,
                        end_reason=result.end_reason,
                        ended_by=result.ended_by,
                        duration_s=result.duration_s,
                        extra_meta=extra_meta or None,
                    )
                    if folder is not None:
                        result.log_dir = str(folder)
                except Exception as exc:
                    log.warning("calllog finish failed: %s", exc)
            self._call_logger = None
            if prev_defaults and any(prev_defaults):
                try:
                    from .audio import set_default_devices
                    set_default_devices(prev_defaults[0], prev_defaults[1])
                except Exception:
                    pass
        return result
