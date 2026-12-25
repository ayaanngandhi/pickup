"""Gemini Live speech-to-speech transport for Pickup.

Supports two Google Live API protocols over WebSocket (using aiohttp, already
installed as an edge-tts dependency — no extra packages required):

1. ``gemini_live_duplex_1`` (model ``gemini-live-duplex-1``):
   Live Interactions API WebSocket
   ``wss://generativelanguage.googleapis.com/v1beta/interactions/live``
   True full-duplex S2S: continuous 16 kHz PCM16 input via ``input.audio.append``,
   24 kHz PCM16 output via ``output.audio.append``, transcripts via
   ``output.transcript.*``, and async tool calling via ``function_call`` /
   ``function_result``.

2. ``gemini_live_1`` (model ``models/gemini-live-1``):
   BidiGenerateContent WebSocket
   ``wss://generativelanguage.googleapis.com/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent``
   Bidirectional S2S: ``setup`` -> ``setupComplete``, 16 kHz PCM16 input via
   ``realtimeInput.audio``, 24 kHz PCM16 output via ``serverContent.modelTurn``,
   transcriptions, interruptions, and ``toolCall`` / ``toolResponse``.

Both modes expose an ``ask_toby(question)`` function tool that queries the
Hermes/Toby brain over HTTP in a background thread so audio streaming never stalls.
"""
from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import queue
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
import requests

from .audio import AudioIO, resample
from .config import Config

log = logging.getLogger("pickup.live")

BIDI_WS_URL = (
    "wss://generativelanguage.googleapis.com/ws/"
    "google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent"
)
INTERACTIONS_LIVE_WS_URL = (
    "wss://generativelanguage.googleapis.com/v1beta/interactions/live"
)

LIVE_IN_RATE = 16000
LIVE_OUT_RATE = 24000
DEFAULT_CHUNK_MS = 60
END_CALL_DRAIN_MAX_S = 2.5

_ENDED_PHONE_STATES = frozenset({
    "idle",
    "closed",
    "ended",
    "disconnected",
    "no-phone-app",
    "gone",
    "",
})

END_CALL_INSTRUCTION = (
    "When the conversation is finished, say a short goodbye, then call the `end_call` "
    "tool to hang up. Do not just go silent — always end with `end_call`."
)

LIVE_BACKEND_MODELS: dict[str, tuple[str, str]] = {
    # backend_id -> (protocol, model_name)
    "gemini_live_1": ("bidi", "models/gemini-live-1"),
    "gemini_live_duplex_1": ("interactions", "gemini-live-duplex-1"),
}


class LiveError(RuntimeError):
    pass


@dataclass
class LiveTurn:
    caller: str
    bot: str


@dataclass
class LiveSessionResult:
    turns: list[LiveTurn] = field(default_factory=list)
    duration_s: float = 0.0
    end_reason: str = "unknown"
    ended_by: str = ""
    end_detail: str = ""
    remote_hangup_detect_s: float | None = None
    setup_ok: bool = False
    audio_bytes_out: int = 0
    ttfa_s: float | None = None
    error: str = ""


def float32_to_pcm16_b64(samples: np.ndarray, src_rate: int = LIVE_IN_RATE) -> str:
    arr = np.asarray(samples, dtype=np.float32).reshape(-1)
    if src_rate != LIVE_IN_RATE and arr.size:
        arr = resample(arr, src_rate, LIVE_IN_RATE)
    pcm = (np.clip(arr, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()
    return base64.b64encode(pcm).decode("ascii")


def pcm16_b64_to_float32(b64_data: str, dst_rate: int = LIVE_OUT_RATE) -> np.ndarray:
    if not b64_data:
        return np.zeros(0, dtype=np.float32)
    raw = base64.b64decode(b64_data)
    if not raw:
        return np.zeros(0, dtype=np.float32)
    # Ensure even byte length for int16
    if len(raw) % 2:
        raw = raw[:-1]
    samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if dst_rate != LIVE_OUT_RATE and samples.size:
        samples = resample(samples, LIVE_OUT_RATE, dst_rate)
    return samples


def resolve_toby_session_id(cfg: Config, session_id: str = "") -> str:
    """Resolve X-Hermes-Session-Id for ask_toby in priority order:
    explicit session_id -> cfg.call.session -> cfg.live.toby_session_id -> cfg.llm.session_id -> fallback.
    """
    for cand in (
        session_id,
        getattr(cfg.call, "session", ""),
        cfg.live.toby_session_id,
        cfg.llm.session_id,
        "pickup-live-20261225",
    ):
        val = (cand or "").strip()
        if val:
            return val
    return "pickup-live-20261225"


def build_live_system_instruction(
    cfg: Config,
    greeting: str = "",
    *,
    duplex: bool = False,
    task: str = "",
) -> str:
    """Build the Toby-on-a-live-phone-call system instruction."""
    base = (getattr(cfg.live, "system", "") or "").strip()
    if not base:
        base = (
            "You are Toby, an AI assistant on a live phone call on behalf of Ayaan. "
            "Keep replies to one or two short, natural spoken sentences. "
            "Reply in the caller's language; if you speak Hindi, write any transcript in Devanagari script. "
            "If you did not catch something, ask briefly. "
            "You can answer simple conversational turns directly, or call ask_toby when you need "
            "Ayaan's personal context, calendar, messages, or a decision from Toby."
        )
    if "end_call" not in base:
        base += f"\n\n{END_CALL_INSTRUCTION}"
    task_text = (task or "").strip()
    if task_text:
        base += f"\n\nCALL BRIEFING (from Toby — Ayaan's Hermes agent):\n{task_text}"
        base += (
            "\n\nAs soon as the call connects, start the call yourself with a brief, "
            "natural greeting and kick off the conversation based on the CALL BRIEFING above."
        )
    elif duplex and greeting:
        base += (
            f" As soon as the call connects, greet the caller briefly by saying: {greeting}"
        )
    return base


def query_toby_brain(
    cfg: Config,
    question: str,
    timeout: float = 30.0,
    *,
    session_id: str = "",
) -> str:
    """Call the Hermes/Toby OpenAI-compatible endpoint for the ask_toby tool."""
    live_cfg = cfg.live
    url = (live_cfg.toby_url or cfg.incoming.hermes_url or "http://192.168.68.129:8642/v1/chat/completions").strip()
    if not url.endswith("/chat/completions"):
        url = url.rstrip("/") + "/chat/completions"
    model = (live_cfg.toby_model or cfg.incoming.hermes_model or "ayaan").strip()
    key_env = (live_cfg.toby_api_key_env or cfg.incoming.api_key_env or "HERMES_API_SERVER_KEY").strip()
    api_key = os.environ.get(key_env, "").strip()
    if not api_key:
        return f"Toby is currently unreachable (missing {key_env})."

    resolved_session = resolve_toby_session_id(cfg, session_id)
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    if resolved_session:
        headers["X-Hermes-Session-Id"] = resolved_session

    payload = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are Toby, Ayaan's assistant. Answer concisely in 1-2 short natural "
                    "spoken sentences because a live voice agent will relay your reply on a phone call."
                ),
            },
            {"role": "user", "content": question},
        ],
        "temperature": 0.3,
        "model_options": {"reasoning": {"enabled": False}},
    }
    try:
        r = requests.post(url, headers=headers, json=payload, timeout=timeout)
    except requests.RequestException as exc:
        log.warning("ask_toby request failed: %s", exc)
        return f"Could not reach Toby right now: {exc}"
    if r.status_code != 200:
        log.warning("ask_toby HTTP %s: %s", r.status_code, r.text[:200])
        return f"Toby returned an error (HTTP {r.status_code})."
    try:
        content = r.json()["choices"][0]["message"]["content"]
        return str(content).strip() or "Toby had no answer."
    except Exception as exc:
        log.warning("ask_toby bad response: %s", exc)
        return "Toby returned an unreadable response."


def _bidi_setup_payload(cfg: Config, model: str, greeting: str = "", task: str = "") -> dict[str, Any]:
    voice = (cfg.live.voice or "Charon").strip()
    setup: dict[str, Any] = {
        "model": model,
        "generationConfig": {
            "responseModalities": ["AUDIO"],
            "speechConfig": {
                "voiceConfig": {
                    "prebuiltVoiceConfig": {
                        "voiceName": voice,
                    }
                }
            },
        },
        "systemInstruction": {
            "parts": [{"text": build_live_system_instruction(cfg, greeting=greeting, duplex=False, task=task)}]
        },
        "inputAudioTranscription": {},
        "outputAudioTranscription": {},
    }
    decls: list[dict[str, Any]] = []
    if cfg.live.enable_toby_tool:
        decls.append(
            {
                "name": "ask_toby",
                "description": (
                    "Ask Toby (Ayaan's personal AI assistant) for information about Ayaan, "
                    "his schedule, messages, preferences, or to take an action."
                ),
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "question": {
                            "type": "STRING",
                            "description": "The question or request to ask Toby.",
                        }
                    },
                    "required": ["question"],
                },
            }
        )
    decls.append(
        {
            "name": "end_call",
            "description": (
                "End and hang up the phone call once the conversation is finished "
                "and you have said a short goodbye."
            ),
            "parameters": {
                "type": "OBJECT",
                "properties": {
                    "reason": {
                        "type": "STRING",
                        "description": "Short reason for ending the call (optional).",
                    }
                },
            },
        }
    )
    setup["tools"] = [{"functionDeclarations": decls}]
    return {"setup": setup}


def _interactions_create_payload(cfg: Config, model: str, greeting: str = "", task: str = "") -> dict[str, Any]:
    voice = (cfg.live.duplex_voice or "Puck").strip()
    language = (cfg.live.language or "en-US").strip()
    gen_cfg: dict[str, Any] = {
        "speech_config": [{"voice": voice, "language": language}],
        "audio_config": {"input_stream": f"audio/pcm;rate={LIVE_IN_RATE}"},
    }
    if cfg.live.thinking_level:
        gen_cfg["thinking_level"] = cfg.live.thinking_level
    payload: dict[str, Any] = {
        "event_type": "interaction.create",
        "model": model,
        "store": False,
        "system_instruction": build_live_system_instruction(cfg, greeting=greeting, duplex=True, task=task),
        "generation_config": gen_cfg,
    }
    tools: list[dict[str, Any]] = []
    if cfg.live.enable_toby_tool:
        tools.append(
            {
                "type": "function",
                "name": "ask_toby",
                "description": (
                    "Ask Toby (Ayaan's personal AI assistant) for information about Ayaan, "
                    "his schedule, messages, preferences, or to take an action."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "question": {
                            "type": "string",
                            "description": "The question or request to ask Toby.",
                        }
                    },
                    "required": ["question"],
                },
            }
        )
    tools.append(
        {
            "type": "function",
            "name": "end_call",
            "description": (
                "End and hang up the phone call once the conversation is finished "
                "and you have said a short goodbye."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "reason": {
                        "type": "string",
                        "description": "Short reason for ending the call (optional).",
                    }
                },
            },
        }
    )
    payload["tools"] = tools
    return payload


class _PlaybackWorker:
    """Dedicated playback thread so audio.write() never blocks WebSocket I/O."""

    def __init__(self, audio: AudioIO):
        self.audio = audio
        self._q: queue.Queue[np.ndarray | None] = queue.Queue()
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._pending = 0
        self._idle_evt = threading.Event()
        self._idle_evt.set()
        self._thread = threading.Thread(target=self._run, name="pickup-live-play", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def enqueue(self, samples: np.ndarray) -> None:
        if samples.size and not self._stop.is_set():
            with self._lock:
                self._pending += 1
                self._idle_evt.clear()
            self._q.put(samples)

    def clear(self) -> None:
        """Drop queued audio immediately on barge-in / interruption / hangup."""
        dropped = 0
        while True:
            try:
                item = self._q.get_nowait()
                if item is not None:
                    dropped += 1
            except queue.Empty:
                break
        if dropped:
            with self._lock:
                self._pending = max(0, self._pending - dropped)
                if self._pending == 0:
                    self._idle_evt.set()

    def wait_drained(self, timeout: float = END_CALL_DRAIN_MAX_S) -> bool:
        """Block until all enqueued audio has finished writing, or until timeout."""
        return self._idle_evt.wait(timeout=max(0.0, timeout))

    def close(self) -> None:
        self._stop.set()
        self.clear()
        self._q.put(None)
        self._thread.join(timeout=2.0)
        with self._lock:
            self._pending = 0
            self._idle_evt.set()

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                item = self._q.get(timeout=0.1)
            except queue.Empty:
                continue
            if item is None:
                break
            try:
                self.audio.write(item)
            except Exception as exc:
                log.warning("live audio write failed: %s", exc)
                break
            finally:
                with self._lock:
                    self._pending = max(0, self._pending - 1)
                    if self._pending == 0:
                        self._idle_evt.set()


class GeminiLiveSession:
    """Runs a full-duplex Gemini Live voice call over an existing AudioIO stream."""

    def __init__(
        self,
        cfg: Config,
        backend_id: str,
        audio: AudioIO,
        *,
        on_turn: Callable[[LiveTurn], None] | None = None,
        phone_state_fn: Callable[[], tuple[str, str]] | None = None,
        toby_fn: Callable[[str], str] | None = None,
        ws_factory: Callable[..., Any] | None = None,
        task: str = "",
        session_id: str = "",
        call_logger: Any = None,
    ):
        if backend_id not in LIVE_BACKEND_MODELS:
            raise LiveError(f"unknown live backend: {backend_id!r}")
        self.cfg = cfg
        self.backend_id = backend_id
        self.protocol, self.model = LIVE_BACKEND_MODELS[backend_id]
        self.audio = audio
        self.on_turn = on_turn
        self.phone_state_fn = phone_state_fn
        self.task = (task or "").strip()
        self.session_id = resolve_toby_session_id(cfg, session_id)
        self.call_logger = call_logger
        self.toby_fn = toby_fn or (lambda q: query_toby_brain(cfg, q, session_id=self.session_id))
        self.ws_factory = ws_factory

    def _api_key(self) -> str:
        env_name = (self.cfg.live.api_key_env or "GEMINI_API_KEY").strip()
        key = os.environ.get(env_name, "").strip()
        if not key:
            raise LiveError(f"{self.backend_id} unavailable: missing {env_name}")
        return key

    def run(self, greeting: str = "", task: str | None = None) -> LiveSessionResult:
        return asyncio.run(self._run_async(greeting=greeting, task=task))

    async def _open_ws(self, key: str):
        if self.ws_factory is not None:
            return self.ws_factory(self.protocol, key)
        import aiohttp

        if self.protocol == "interactions":
            url = INTERACTIONS_LIVE_WS_URL
            headers = {"x-goog-api-key": key}
        else:
            url = f"{BIDI_WS_URL}?key={key}"
            headers = {}

        session = aiohttp.ClientSession()
        try:
            ws = await session.ws_connect(url, headers=headers, timeout=20, heartbeat=20.0)
        except Exception:
            await session.close()
            raise
        return _AiohttpWsWrapper(session, ws)

    async def _run_async(self, greeting: str = "", task: str | None = None) -> LiveSessionResult:
        result = LiveSessionResult()
        started = time.monotonic()
        key = self._api_key()
        effective_task = (self.task if task is None else (task or "")).strip()

        ws_ctx = await self._open_ws(key)
        playback = _PlaybackWorker(self.audio)
        playback.start()

        stop_evt = asyncio.Event()
        last_activity = [time.monotonic()]
        active_tools = [0]
        end_claimed = [False]
        ws_send_lock = asyncio.Lock()

        async def send_json(obj: dict[str, Any]) -> None:
            async with ws_send_lock:
                await ws_ctx.send_json(obj)

        async def send_tool_response(call_id: str, name: str, tool_res: dict[str, Any]) -> None:
            if self.protocol == "interactions":
                await send_json({
                    "event_type": "function_result",
                    "call_id": call_id,
                    "name": name,
                    "result": tool_res,
                })
            else:
                await send_json({
                    "toolResponse": {
                        "functionResponses": [
                            {
                                "id": call_id,
                                "name": name,
                                "response": tool_res,
                            }
                        ]
                    }
                })

        def record_turn(caller_text: str, bot_text: str) -> None:
            c = (caller_text or "").strip()
            b = (bot_text or "").strip()
            if not c and not b:
                return
            turn = LiveTurn(caller=c, bot=b)
            result.turns.append(turn)
            if self.on_turn:
                try:
                    self.on_turn(turn)
                except Exception:
                    pass

        try:
            # 1. Handshake
            if self.protocol == "interactions":
                await send_json(_interactions_create_payload(self.cfg, self.model, greeting=greeting, task=effective_task))
            else:
                await send_json(_bidi_setup_payload(self.cfg, self.model, greeting=greeting, task=effective_task))

            msg = await asyncio.wait_for(ws_ctx.receive_json(), timeout=20.0)
            if msg is None:
                result.end_reason = "remote_close"
                result.error = "WebSocket closed before setup completed"
                return result
            if self.protocol == "interactions":
                if msg.get("event_type") == "error":
                    err = msg.get("error", {})
                    result.end_reason = "error"
                    result.error = f"{err.get('code', 'error')}: {err.get('message', str(err))}"
                    log.error("Gemini Live Duplex setup error: %s", result.error)
                    return result
                if msg.get("event_type") != "interaction.created":
                    log.warning("Unexpected first duplex event: %s", msg.get("event_type"))
                result.setup_ok = True
                log.info("live duplex connected (%s, id=%s)", self.model, msg.get("interaction_id", ""))
            else:
                if "setupComplete" not in msg:
                    log.warning("Unexpected first bidi message: %s", list(msg.keys()))
                result.setup_ok = True
                log.info("live bidi connected (%s)", self.model)
                if effective_task:
                    kickoff = (
                        "The call just connected. Start the call now with a brief, natural "
                        "greeting and kick off the conversation based on your CALL BRIEFING."
                    )
                    if greeting:
                        kickoff += f" You may open with: {greeting}"
                    await send_json({
                        "clientContent": {
                            "turns": [{"role": "user", "parts": [{"text": kickoff}]}],
                            "turnComplete": True,
                        }
                    })
                elif greeting:
                    await send_json({
                        "clientContent": {
                            "turns": [
                                {
                                    "role": "user",
                                    "parts": [{"text": f"The call just connected. Greet the caller by saying: {greeting}"}],
                                }
                            ],
                            "turnComplete": True,
                        }
                    })

            last_activity[0] = time.monotonic()

            # 2. Audio capture task (dedicated thread -> asyncio queue)
            in_q: asyncio.Queue[np.ndarray] = asyncio.Queue(maxsize=32)
            loop = asyncio.get_running_loop()
            cap_stop = threading.Event()
            chunk_frames = max(160, int(self.audio.in_rate * DEFAULT_CHUNK_MS / 1000))

            def _capture_thread() -> None:
                while not cap_stop.is_set():
                    try:
                        chunk = self.audio.read(chunk_frames)
                    except Exception as exc:
                        log.warning("live audio read failed: %s", exc)
                        break
                    if cap_stop.is_set():
                        break
                    try:
                        loop.call_soon_threadsafe(_put_drop_oldest, in_q, chunk)
                    except RuntimeError:
                        break

            cap_thread = threading.Thread(target=_capture_thread, name="pickup-live-cap", daemon=True)
            cap_thread.start()

            async def sender_loop() -> None:
                vad_thresh = getattr(self.cfg.vad, "energy", 0.004)
                while not stop_evt.is_set():
                    try:
                        chunk = await asyncio.wait_for(in_q.get(), timeout=0.2)
                    except asyncio.TimeoutError:
                        # For duplex-1, keep feeding silence if capture is momentarily dry
                        if self.protocol == "interactions" and not stop_evt.is_set():
                            silent = np.zeros(int(LIVE_IN_RATE * 0.1), dtype=np.float32)
                            b64 = float32_to_pcm16_b64(silent, LIVE_IN_RATE)
                            await send_json({"event_type": "input.audio.append", "data": b64})
                        continue
                    if chunk.size:
                        if self.call_logger is not None:
                            self.call_logger.add_caller_audio(chunk, self.audio.in_rate)
                        level = float(np.sqrt(np.mean(chunk * chunk)))
                        if level >= vad_thresh:
                            last_activity[0] = time.monotonic()
                    b64 = float32_to_pcm16_b64(chunk, self.audio.in_rate)
                    if self.protocol == "interactions":
                        await send_json({"event_type": "input.audio.append", "data": b64})
                    else:
                        await send_json({
                            "realtimeInput": {
                                "audio": {
                                    "mimeType": f"audio/pcm;rate={LIVE_IN_RATE}",
                                    "data": b64,
                                }
                            }
                        })

            async def handle_tool_call(call_id: str, name: str, args: dict[str, Any]) -> None:
                active_tools[0] += 1
                last_activity[0] = time.monotonic()
                try:
                    if name == "end_call":
                        reason = str((args or {}).get("reason") or "").strip()
                        if end_claimed[0] or stop_evt.is_set():
                            log.info("tool end_call ignored (already ending: %s)", result.end_reason)
                            if not stop_evt.is_set():
                                try:
                                    await send_tool_response(call_id, name, {"ok": True, "status": "already_ending"})
                                except Exception:
                                    pass
                            return
                        end_claimed[0] = True
                        result.end_reason = "agent_hangup"
                        result.ended_by = "agent"
                        result.end_detail = reason
                        log.info("tool end_call(reason=%r)", reason)
                        event_line = f"[agent ended call: {reason}]" if reason else "[agent ended call]"
                        if self.call_logger is not None:
                            self.call_logger.add_event(event_line)
                        try:
                            await send_tool_response(
                                call_id,
                                name,
                                {"ok": True, "status": "hanging_up", "reason": reason},
                            )
                        except Exception as exc:
                            log.warning("end_call ack send failed: %s", exc)
                        # Let any final goodbye audio finish playing (up to END_CALL_DRAIN_MAX_S).
                        await asyncio.to_thread(playback.wait_drained, END_CALL_DRAIN_MAX_S)
                        stop_evt.set()
                        return

                    if name == "ask_toby":
                        question = str((args or {}).get("question") or "").strip()
                        log.info("tool ask_toby(%r)", question)
                        if self.call_logger is not None:
                            self.call_logger.add_transcript("ask_toby", f"Q: {question}")
                        answer = await asyncio.to_thread(self.toby_fn, question)
                        log.info("tool ask_toby -> %s", answer[:160])
                        if self.call_logger is not None:
                            self.call_logger.add_transcript("ask_toby", f"A: {answer}")
                        tool_res = {"answer": answer}
                    else:
                        tool_res = {"error": f"unknown tool: {name}"}

                    if not stop_evt.is_set():
                        await send_tool_response(call_id, name, tool_res)
                        last_activity[0] = time.monotonic()
                except Exception as exc:
                    log.warning("tool %s failed: %s", name, exc)
                finally:
                    active_tools[0] = max(0, active_tools[0] - 1)

            tool_tasks: set[asyncio.Task] = set()

            def spawn_tool(call_id: str, name: str, args: dict[str, Any]) -> None:
                t = asyncio.create_task(handle_tool_call(call_id, name, args))
                tool_tasks.add(t)
                t.add_done_callback(tool_tasks.discard)

            async def receiver_loop() -> None:
                # Transcript buffers
                bidi_in_buf: list[str] = []
                bidi_out_buf: list[str] = []
                # Duplex transcript tracking: transcript_id -> (source, parts)
                duplex_tr: dict[str, tuple[str, list[str]]] = {}
                pending_caller: list[str] = []

                while not stop_evt.is_set():
                    try:
                        data = await asyncio.wait_for(ws_ctx.receive_json(), timeout=0.5)
                    except asyncio.TimeoutError:
                        continue
                    if data is None:
                        if result.end_reason == "unknown":
                            result.end_reason = "remote_close"
                        stop_evt.set()
                        break

                    if self.protocol == "interactions":
                        et = data.get("event_type", "")
                        if et == "error":
                            err = data.get("error", {})
                            result.end_reason = "error"
                            result.error = f"{err.get('code', 'error')}: {err.get('message', str(err))}"
                            log.error("Gemini Live Duplex error: %s", result.error)
                            stop_evt.set()
                            break
                        elif et == "output.audio.append":
                            b64 = data.get("data") or ""
                            if b64:
                                last_activity[0] = time.monotonic()
                                if result.ttfa_s is None:
                                    result.ttfa_s = time.monotonic() - started
                                samples = pcm16_b64_to_float32(b64, self.audio.out_rate)
                                result.audio_bytes_out += len(base64.b64decode(b64))
                                if self.call_logger is not None:
                                    self.call_logger.add_bot_audio(samples, self.audio.out_rate)
                                if not stop_evt.is_set():
                                    playback.enqueue(samples)
                        elif et in ("output.audio.cancel", "output.audio.interrupted"):
                            playback.clear()
                            last_activity[0] = time.monotonic()
                        elif et == "output.transcript.start":
                            tid = str(data.get("transcript_id") or "")
                            src = str(data.get("source") or "model")
                            duplex_tr[tid] = (src, [])
                        elif et == "output.transcript.delta":
                            tid = str(data.get("transcript_id") or "")
                            txt = str(data.get("text") or data.get("delta") or "")
                            if tid in duplex_tr and txt:
                                duplex_tr[tid][1].append(txt)
                                last_activity[0] = time.monotonic()
                        elif et == "output.transcript.stop":
                            tid = str(data.get("transcript_id") or "")
                            entry = duplex_tr.pop(tid, None)
                            if entry:
                                src, parts = entry
                                text = "".join(parts).strip()
                                if text:
                                    if src == "user":
                                        log.info("caller: %s", text)
                                        if self.call_logger is not None:
                                            self.call_logger.add_transcript("caller", text)
                                        pending_caller.append(text)
                                    else:
                                        log.info("bot: %s", text)
                                        if self.call_logger is not None:
                                            self.call_logger.add_transcript("bot", text)
                                        c_text = " ".join(pending_caller).strip()
                                        pending_caller.clear()
                                        record_turn(c_text, text)
                        elif et == "function_call":
                            call_id = str(data.get("call_id") or data.get("id") or "")
                            name = str(data.get("name") or "")
                            args = data.get("arguments") or data.get("args") or {}
                            if isinstance(args, str):
                                try:
                                    args = json.loads(args)
                                except Exception:
                                    args = {"question": args}
                            if name:
                                spawn_tool(call_id, name, args)
                        elif et in ("interaction.completed", "interaction.cancelled", "go_away"):
                            if not end_claimed[0] and result.end_reason == "unknown":
                                result.end_reason = "go_away" if et == "go_away" else "remote_close"
                                result.ended_by = "timeout" if et == "go_away" else "caller"
                            stop_evt.set()
                            break
                    else:
                        # BidiGenerateContent protocol
                        if "goAway" in data:
                            log.info("Gemini Live goAway: %s", data["goAway"])
                            if not end_claimed[0] and result.end_reason == "unknown":
                                result.end_reason = "go_away"
                                result.ended_by = "timeout"
                            stop_evt.set()
                            break

                        tc = data.get("toolCall")
                        if tc and isinstance(tc.get("functionCalls"), list):
                            for fc in tc["functionCalls"]:
                                spawn_tool(
                                    str(fc.get("id") or ""),
                                    str(fc.get("name") or ""),
                                    fc.get("args") or {},
                                )

                        sc = data.get("serverContent") or {}
                        if sc.get("interrupted"):
                            playback.clear()
                            last_activity[0] = time.monotonic()

                        in_tr = sc.get("inputTranscription")
                        if isinstance(in_tr, dict) and in_tr.get("text"):
                            bidi_in_buf.append(str(in_tr["text"]))
                            last_activity[0] = time.monotonic()

                        out_tr = sc.get("outputTranscription")
                        if isinstance(out_tr, dict) and out_tr.get("text"):
                            bidi_out_buf.append(str(out_tr["text"]))
                            last_activity[0] = time.monotonic()

                        mt = sc.get("modelTurn") or {}
                        for part in mt.get("parts") or []:
                            inline = part.get("inlineData")
                            if isinstance(inline, dict) and inline.get("data"):
                                mime = str(inline.get("mimeType") or "")
                                if "audio" in mime or not mime:
                                    b64 = inline["data"]
                                    last_activity[0] = time.monotonic()
                                    if result.ttfa_s is None:
                                        result.ttfa_s = time.monotonic() - started
                                    samples = pcm16_b64_to_float32(b64, self.audio.out_rate)
                                    result.audio_bytes_out += len(base64.b64decode(b64))
                                    if self.call_logger is not None:
                                        self.call_logger.add_bot_audio(samples, self.audio.out_rate)
                                    playback.enqueue(samples)
                            elif "text" in part and part["text"] and not out_tr:
                                bidi_out_buf.append(str(part["text"]))

                        if sc.get("turnComplete"):
                            c_text = "".join(bidi_in_buf).strip()
                            b_text = "".join(bidi_out_buf).strip()
                            bidi_in_buf.clear()
                            bidi_out_buf.clear()
                            if c_text:
                                log.info("caller: %s", c_text)
                                if self.call_logger is not None:
                                    self.call_logger.add_transcript("caller", c_text)
                            if b_text:
                                log.info("bot: %s", b_text)
                                if self.call_logger is not None:
                                    self.call_logger.add_transcript("bot", b_text)
                            record_turn(c_text, b_text)

                # Flush any remaining caller text
                if pending_caller:
                    record_turn(" ".join(pending_caller).strip(), "")

            async def watchdog_loop() -> None:
                max_s = float(self.cfg.call.max_seconds or 240.0)
                idle_s = float(self.cfg.live.silence_hangup_s or self.cfg.call.idle_hangup_s or 0.0)
                poll_s = max(0.05, float(self.cfg.live.phone_poll_s or 1.0))
                last_poll = 0.0
                saw_active = False
                last_active_at: float | None = None

                while not stop_evt.is_set():
                    now = time.monotonic()
                    if now - started >= max_s:
                        if not end_claimed[0]:
                            end_claimed[0] = True
                            result.end_reason = "max_duration"
                            result.ended_by = "timeout"
                        stop_evt.set()
                        break
                    if idle_s > 0 and active_tools[0] == 0 and (now - last_activity[0]) >= idle_s:
                        if not end_claimed[0]:
                            end_claimed[0] = True
                            result.end_reason = "idle"
                            result.ended_by = "timeout"
                        stop_evt.set()
                        break
                    if self.phone_state_fn is not None and (now - last_poll) >= poll_s:
                        last_poll = now
                        t_poll = time.monotonic()
                        try:
                            raw_state = await asyncio.to_thread(self.phone_state_fn)
                            if isinstance(raw_state, tuple):
                                state, detail = raw_state[0], (raw_state[1] if len(raw_state) > 1 else "")
                            else:
                                state, detail = raw_state, ""
                        except Exception as exc:
                            state, detail = "unknown", str(exc)
                        state_norm = str(state or "").strip().lower()
                        detail_norm = str(detail or "").strip().lower()
                        if state_norm == "active":
                            saw_active = True
                            last_active_at = time.monotonic()
                        else:
                            phone_ended = (
                                state_norm in _ENDED_PHONE_STATES
                                or (state_norm == "unknown" and ("no-phone-app" in detail_norm or "dialer gone" in detail_norm))
                            )
                            if phone_ended and (saw_active or (now - started) >= 3.0):
                                poll_dur = time.monotonic() - t_poll
                                since_active = (
                                    (time.monotonic() - last_active_at)
                                    if last_active_at is not None
                                    else 0.0
                                )
                                playback.clear()
                                log.info(
                                    "caller ended call (phone_state=%s, poll=%.2fs, since_last_active=%.2fs); ending live session",
                                    state_norm or "empty",
                                    poll_dur,
                                    since_active,
                                )
                                if not end_claimed[0]:
                                    end_claimed[0] = True
                                    result.end_reason = "remote_hangup"
                                    result.ended_by = "caller"
                                    result.remote_hangup_detect_s = round(since_active, 3)
                                    if self.call_logger is not None:
                                        self.call_logger.add_event("[caller ended the call]")
                                stop_evt.set()
                                break
                    await asyncio.sleep(0.1)

            tasks = [
                asyncio.create_task(sender_loop(), name="live-sender"),
                asyncio.create_task(receiver_loop(), name="live-receiver"),
                asyncio.create_task(watchdog_loop(), name="live-watchdog"),
            ]
            try:
                await stop_evt.wait()
            finally:
                cap_stop.set()
                for t in tasks:
                    t.cancel()
                for t in list(tool_tasks):
                    t.cancel()
                await asyncio.gather(*tasks, *tool_tasks, return_exceptions=True)
                cap_thread.join(timeout=1.5)
                if self.protocol == "interactions":
                    try:
                        await send_json({"event_type": "interaction.complete"})
                    except Exception:
                        pass
        finally:
            playback.close()
            try:
                await ws_ctx.close()
            except Exception:
                pass
            result.duration_s = time.monotonic() - started
        return result


def _put_drop_oldest(q: asyncio.Queue, item: Any) -> None:
    if q.full():
        try:
            q.get_nowait()
        except asyncio.QueueEmpty:
            pass
    try:
        q.put_nowait(item)
    except asyncio.QueueFull:
        pass


class _AiohttpWsWrapper:
    """Thin adapter around aiohttp ClientWebSocketResponse for clean mocking in tests."""

    def __init__(self, session: Any, ws: Any):
        self._session = session
        self._ws = ws

    async def send_json(self, obj: dict[str, Any]) -> None:
        await self._ws.send_json(obj)

    async def receive_json(self) -> dict[str, Any] | None:
        import aiohttp

        msg = await self._ws.receive()
        if msg.type in (aiohttp.WSMsgType.TEXT, aiohttp.WSMsgType.BINARY):
            raw = msg.data.decode("utf-8", "replace") if isinstance(msg.data, bytes) else msg.data
            return json.loads(raw)
        if msg.type in (aiohttp.WSMsgType.CLOSE, aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.CLOSING):
            if msg.data or msg.extra:
                log.info("live ws closed: code=%s reason=%s", msg.data, msg.extra)
            return None
        if msg.type == aiohttp.WSMsgType.ERROR:
            log.error("live ws error: %s", self._ws.exception())
            return None
        return None

    async def close(self) -> None:
        try:
            await self._ws.close()
        finally:
            await self._session.close()


def smoke_test_live(cfg: Config, backend_id: str = "gemini_live_duplex_1",
                    duration_s: float = 6.0) -> LiveSessionResult:
    """Network smoke test without a phone call: connect, verify setup, receive audio."""
    from .audio import FileIO

    silent = np.zeros(int(LIVE_IN_RATE * (duration_s + 2.0)), dtype=np.float32)
    audio = FileIO(silent, in_rate=LIVE_IN_RATE, out_rate=LIVE_OUT_RATE)
    audio.start()

    test_cfg = Config()
    test_cfg.live = cfg.live
    test_cfg.call.max_seconds = duration_s
    test_cfg.call.idle_hangup_s = duration_s + 5.0
    test_cfg.live.silence_hangup_s = 0.0

    sess = GeminiLiveSession(test_cfg, backend_id, audio)
    try:
        return sess.run(greeting="Hello, this is Toby calling on behalf of Ayaan.")
    finally:
        audio.close()
