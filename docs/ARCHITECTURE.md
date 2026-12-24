# Architecture

## The idea

A phone call is three loops stacked on top of each other:

1. **The line** — a cellular call. We use the iPhone's SIM via Apple's Continuity
   ("Calls on Other Devices"): FaceTime on the MacBook places and ends calls on the
   iPhone's line.
2. **The audio bridge** — the MacBook is the call's microphone and speaker. A
   virtual audio device (BlackHole 2ch) makes the bot a normal "microphone" for
   FaceTime and a normal "speaker" (the caller's voice) for the bot.
3. **The brain** — STT → LLM → TTS, one turn at a time, half duplex.

```
  caller (real phone)
        │  cellular
        ▼
   iPhone 11  ── Continuity ──► FaceTime.app (MacBook)
                                    │ in:  mic = BlackHole 2ch
                                    │ out: default output → Multi-Output (BlackHole + speakers)
                                    ▼
                          ┌───────────────────┐
                          │  BlackHole 2ch    │  ← one virtual device, both directions
                          └───────────────────┘
                            ▲ (bot writes TTS)        │ (bot reads caller)
                            │                         ▼
                       pickup: TTS ◄── LLM ◄── STT ◄── VAD (Listener)
```

## Modules (v0.1)

| module | role |
|---|---|
| `config.py` | dataclasses; `config.toml` overlaid with `PICKUP_<SECTION>_<KEY>` env vars; secrets from env (`~/.config/pickup/env`) |
| `audio.py` | `AudioIO` ABC → `SoundDeviceIO` (PortAudio, real devices) and `FileIO` (scripted caller, for tests). WAV helpers. |
| `vad.py` | `Listener`: 20 ms blocks, RMS energy gate, opens on 3 loud blocks, closes after `silence_s` quiet; drops < `min_speech_s`; caps at `max_utterance_s`. |
| `stt.py` | `GroqStt` — multipart WAV upload to Groq `whisper-large-v3-turbo`; `ScriptedStt` for tests. |
| `llm.py` | `ChatLlm` — OpenAI-compatible `/chat/completions`, system prompt + rolling history; `EchoLlm` for tests. |
| `tts.py` | `EdgeTts` — edge-tts streamed MP3, decoded with macOS `afconvert` (PyAV fallback). `SilentTts` for tests. |
| `telephony.py` | `MacDialer` — `open tel://<number>`, clicks the macOS confirm banner via System Events, hang-up via FaceTime UI; `MockDialer` for tests. |
| `session.py` | `CallSession.run()` — dial → greeting → loop { listen → stt → llm → say } → hang up; returns `CallResult`. |
| `doctor.py` | Environment checks. |
| `cli.py` | `pickup doctor | devices | say | call`. |

## Design decisions

- **Dependency injection everywhere.** `CallSession` receives audio/stt/llm/tts/dialer.
  Unit tests run the real loop against `FileIO` + `ScriptedStt` + `EchoLlm` +
  `SilentTts` + `MockDialer` — no device, no network, no keys.
- **Synchronous, blocking.** v1 is a straight-line loop; nothing is threaded.
  Reads block in PortAudio, `write()` blocks until playback is queued.
- **16 kHz in, 24 kHz out.** Matches the phone band and edge-tts' native 24 kHz.
- **TTS decode via `afconvert`.** macOS ships it — no ffmpeg, no PyAV needed for the
  happy path.
- **Dial is `tel://` only.** `facetime://` / `facetime-audio://` are FaceTime-over-data
  and fail for normal phone numbers. `tel://` requires the Confirm banner click
  (macOS always shows it); that needs Accessibility for `/usr/bin/osascript`.
  `--manual` skips the automation for a first test.
- **Half duplex in v1.** We don't listen while speaking and don't barge in.
  Gather: those are on the roadmap (ROADMAP.md).
- **Numbers are never dialled without an explicit `pickup call <number>`** — no
  auto-dialling from any other code path.

## What is not built yet (v0.2 →)

See `ROADMAP.md`: barge-in / full duplex listening, streaming STT, Gemini 4 Live
option, incoming call answering, tool calls (actually booking), DTMF via keypad
digits instead of tones, per-call logging to disk, a wake/scheduling layer.
