# Architecture

`pickup` bridges a real cellular phone call on macOS (via iPhone Continuity +
Phone.app) to either **Gemini Live speech-to-speech** (primary mode) or a classic
**STT → OpenAI-compatible LLM → TTS** pipeline.

---

## High-level data flow

```
  Caller (cellular)
         │
         ▼
    iPhone SIM ── Continuity ──► Phone.app (macOS)
                                    │ out: caller voice -> CallBridgeSpk 2ch
                                    │ in:  bot voice    <- CallBridgeMic 2ch
                                    ▼
                            ┌───────────────┐
                            │  CallSession  │  (pickup/session.py)
                            └───────┬───────┘
                                    │  1. dial() via MacDialer
                                    │  2. _wait_for_answer() — blocks until pickup!
                                    │  3. start CallLogger + AudioIO ONLY after pickup
                    ┌───────────────┴───────────────┐
                    ▼ (primary)                     ▼ (classic pipeline)
          ┌───────────────────┐           ┌───────────────────────────────┐
          │ GeminiLiveSession │           │ VAD -> STT -> ChatLlm -> TTS  │
          │  (bidi / duplex)  │           │  (any OpenAI-compat endpoint) │
          │  KeyRing rotation │           └───────────────────────────────┘
          │  Tools: ask_toby, │
          │         end_call  │
          └───────────────────┘
                    │
                    ▼ (hangup -> finally)
         hangup() -> close AudioIO -> CallLogger.finish() -> call.wav + meta.json
```

---

## Call lifecycle (pickup-only activation & recording window)

1. **Dial (`MacDialer.dial`)** — opens `tel://<number>` and confirms the macOS
   call popover via Hammerspoon AX (`scripts/macos/phone_confirm.lua`).
2. **Wait for pickup (`CallSession._wait_for_answer`)** — polls Phone.app's
   accessibility state until `state == "active"` with a live `mm:ss` call timer
   (bounded by `call.answer_timeout_s`).
   - **If never answered**: `CallSession` hangs up, logs a single info line, sets
     `end_reason = "no_answer"`, and returns **without** opening a Gemini Live
     session, starting audio capture, or creating a call-log folder.
3. **Post-pickup activation** — immediately after pickup:
   - `CallLogger.start()` sets `t0` (recording start = pickup).
   - `AudioIO.start()` opens the virtual audio streams so zero pre-pickup audio
     can enter `call.wav`.
   - `GeminiLiveSession` connects over WebSocket and tells the model the call has
     just been picked up so it greets the caller first (following any `CALL BRIEFING`).
4. **Hangup & teardown (`finally`)**:
   - **Caller-side hangup**: `watchdog_loop` polls `phone_state_fn` and exits
     immediately when Phone.app leaves `active`, clearing playback and logging
     `[caller ended the call]`.
   - **Agent-side hangup (`end_call` tool)**: the model says a short goodbye and
     calls `end_call(reason)`. `GeminiLiveSession` waits for the goodbye audio
     stream to finish + playback queue to drain (bounded by `END_CALL_MAX_WAIT_S`),
     then exits cleanly.
   - `CallSession.finally` hangs up Phone.app, closes `AudioIO`, calls
     `CallLogger.finish()` (recording end = hangup), and restores macOS default
     audio devices.

---

## Modes

### 1. Gemini Live S2S (primary)
Selected when `tts.backend` or `llm.backend` is `gemini_live_1` or
`gemini_live_duplex_1` (see [`docs/PROVIDERS.md`](PROVIDERS.md)):
- **`gemini_live_1`** (`models/gemini-live-1`, `BidiGenerateContent` WebSocket):
  16 kHz PCM16 input, 24 kHz PCM16 output, input/output transcriptions, barge-in
  interruption handling, and function calling (`ask_toby`, `end_call`).
- **`gemini_live_duplex_1`** (`gemini-live-duplex-1`, Live Interactions WebSocket):
  true full-duplex continuous streaming with async function calling. Because
  `gemini-live-duplex-1` streams 24 kHz audio faster than real time (~2–3 s lead)
  and intentionally omits server-side `output.interrupted` events (and does not
  support manual VAD or per-reply cancel events), `GeminiLiveSession` runs a
  client-side barge-in detector in the duplex branch: when caller RMS speech
  exceeds `live.duplex_barge_in_energy` (default: `vad.energy`) for at least
  `live.duplex_barge_in_min_s` (default `0.2 s`) while bot playback is active,
  `pickup` clears `_PlaybackWorker` immediately and suppresses remaining
  `output.audio.append` chunks from that interrupted reply until the next
  stream/transcript/turn boundary (while continuing to stream `input.audio.append`
  so the model hears and answers the caller next). Barge-in is disabled when
  playback is idle, and the `gemini_live_1` (bidi) path is unaffected.
- Default voice for both protocols is **`Rami`** (`live.voice` / `live.duplex_voice`).

### 2. Classic pipeline (STT → LLM → TTS)
Half-duplex turn-taking loop:
- **VAD (`pickup/vad.py`)**: energy-gated utterance endpointing.
- **STT (`pickup/stt.py`)**: `GroqStt` (`whisper-large-v3-turbo`) or `ScriptedStt`.
- **LLM (`pickup/llm.py`)**: `ChatLlm` — talks to any OpenAI-compatible
  `/v1/chat/completions` server (Ollama, vLLM, OpenRouter, NVIDIA NIM, Hermes, etc.).
- **TTS (`pickup/tts.py`)**: `EdgeTts` (cloud, auto-switches to Hindi voice on
  Devanagari) or isolated local worker engines (`kokoro`, `kitten`, `chatterbox`,
  `f5` via `pickup/tts_worker.py`).

---

## Task briefings & tools

- **Task briefs**: pass `--task "..."` or `--task-file path.md` (or set
  `call.task` / `call.task_file`). Injected as a `CALL BRIEFING` block into the
  system instruction so the model greets naturally and pursues the call goal.
- **`ask_toby(question)`**: runs in a background thread (`asyncio.to_thread`) so
  audio streaming never stalls. Queries the configured OpenAI-compatible assistant
  endpoint (`live.toby_url` / `incoming.hermes_url`) with optional
  `X-Hermes-Session-Id` (`--session` / `call.session` / `live.toby_session_id`).
- **`end_call(reason)`**: lets the voice model end the call once done, draining
  final goodbye audio before hanging up.

---

## API key ring (`pickup/keys.py`)

- Generic provider registry (`PROVIDER_KEY_SPECS`: `gemini`, `groq`, `nvidia`,
  `openai`), each reading a list env var (e.g. `GEMINI_API_KEYS`) plus a
  single-key fallback (`GEMINI_API_KEY`).
- Persists per-key exhaustion state (keyed by SHA-256 fingerprint — never raw keys)
  in `~/.config/pickup/key_state.json` (configurable via `live.key_state_file` or
  `PICKUP_KEY_STATE_FILE`).
- On HTTP 429 / `RESOURCE_EXHAUSTED` / `rate_limit_exceeded` / quota errors,
  `GeminiLiveSession` marks the key exhausted and rotates to the next healthy key
  (once per key). If all keys are exhausted, fails clearly with the earliest
  reopen time.

---

## Per-call logging (`pickup/calllog.py`)

Each answered call writes one folder `<YYYY-MM-DD_HHMMSS>_<digits>/`:
- `call.wav` — single 24 kHz mono PCM16 file mixing caller and bot audio on their
  true wall-clock timeline (preserving pauses, gaps, and overlaps, clipped safely).
- `transcript.txt` — timestamp-ordered `caller:`, `bot:`, `ask_toby:`, and hangup
  event lines.
- `meta.json` — start/end timestamps, number, mode, backend, model, voice, task,
  session id, turns, `end_reason`, `ended_by`, durations, and storage backend.
- `call.log` — captured Python log lines for the call.

Storage resolution (`resolve_calllog_base`):
1. Explicit `calllog.dir` if configured and writable.
2. On macOS: already-mounted SMB/NAS share or `mount_smbfs` of `calllog.nas_url`
   (if configured) under `calllog.subdir`.
3. Automatic fallback to `calllog.local_dir` (`~/Library/Logs/pickup/calls`),
   syncable later with `pickup sync-calls`.

---

## Modules

| Module | Role |
|---|---|
| `pickup/config.py` | Dataclass config, TOML loader/updater, `PICKUP_*` overrides, `~/.config/pickup/env` loader |
| `pickup/keys.py` | Provider key-ring, quota-error detection, reset-time parser, persistent `key_state.json`, `pickup keys` |
| `pickup/live.py` | `GeminiLiveSession` (Bidi + Interactions Duplex WebSockets), `ask_toby`, `end_call`, key rotation |
| `pickup/session.py` | `CallSession` orchestrator, pickup-only wait/start, recording window, audio routing |
| `pickup/audio.py` | `AudioIO` ABC, `SoundDeviceIO`, `FileIO`, resampling & WAV helpers |
| `pickup/vad.py` | Energy-gated utterance endpointing for classic pipeline |
| `pickup/stt.py` | `GroqStt`, `ScriptedStt` |
| `pickup/llm.py` | `ChatLlm` (any OpenAI-compatible endpoint), `EchoLlm`, `BRAIN_SPECS` |
| `pickup/tts.py` | `EdgeTts`, `WorkerTts` (`kokoro`, `kitten`, `chatterbox`, `f5`), `TTS_SPECS` |
| `pickup/calllog.py` | `CallLogger`, single mixed `call.wav` renderer, NAS/local storage & `sync-calls` |
| `pickup/telephony.py` | `MacDialer` (Phone.app via Hammerspoon AX), `MockDialer` |
| `pickup/incoming.py` | `phone_state()` + `pickup watch` incoming-call notifier |
| `pickup/doctor.py` | Environment, device, permission, and key-pool diagnostics |
| `pickup/cli.py` | CLI entry point (`pickup <subcommand>`) |
| `app/pickup_app.swift` | macOS menu-bar app (`Pickup.app`) with Voice, Brain, and Keys submenus |
