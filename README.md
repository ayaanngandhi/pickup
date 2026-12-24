# pickup

**An AI phone-call pipeline.** Your MacBook acts as the audio bridge for your
iPhone's cellular line: pickup dials through Continuity ("Calls on Other
Devices"), listens to the caller, thinks, and talks back — then hangs up.

```
               MacBook Pro (this repo runs here)
   +--------------------------------------------------------------+
   |  FaceTime  <-- BlackHole 2ch (virtual audio) -->  pickup     |
   |     |                                              |         |
   |     | Continuty call to iPhone's SIM                |         |
   +-----|-----------------------------------------------|---------+
         v                                                v
   iPhone 11 (SIM)  ---cellular call--->  Restaurant   STT -> LLM -> TTS
```

## Status — v0.1.0 (the core loop)

- [x] Audio I/O abstraction: `SoundDeviceIO` (real devices) / `FileIO` (offline)
- [x] Energy-based endpointing (VAD) — half-duplex turn taking
- [x] STT: Groq `whisper-large-v3-turbo` (REST)
- [x] LLM: any OpenAI-compatible chat endpoint (default: DeepSeek v4.1 Flash via opencode-go)
- [x] TTS: `edge-tts` (Voices: en-IN-NeerjaNeural / hi-IN-SwaraNeural), mp3 decoded with macOS `afconvert`
- [x] Dial / hang up via FaceTime (`tel://` URL + System Events banner confirm)
- [x] `pickup doctor` diagnostics
- [ ] BlackHole install + real call (needs admin / Accessibility permission) — see docs/PROGRESS.md
- See `docs/ROADMAP.md` for what's next (barge-in, incoming calls, tool calls…)

## Quick start

```bash
# macOS, Python 3.11+
python3.12 -m venv .venv
.venv/bin/pip install -e .

mkdir -p ~/.config/pickup
cp config.example.toml ~/.config/pickup/config.toml
cat > ~/.config/pickup/env <<'EOF'
GROQ_API_KEY=...
OPENCODE_GO_API_KEY=...
EOF
chmod 600 ~/.config/pickup/env

.venv/bin/pickup doctor            # what's ready, what's missing
.venv/bin/pickup devices           # audio devices
.venv/bin/pickup call +91XXXXXXXXXX
```

`docs/SETUP.md` has the one-time macOS setup (BlackHole audio driver, FaceTime
Continuity settings, the Accessibility permission for call control).

## Layout

```
pickup/
  config.py      dataclass config, TOML file + PICKUP_* env overrides
  audio.py       AudioIO ABC, SoundDeviceIO, FileIO, wav helpers
  vad.py         Listener — energy-gated utterance endpointing
  stt.py         GroqStt (whisper-large-v3-turbo), ScriptedStt
  llm.py         ChatLlm (OpenAI-compatible), EchoLlm
  tts.py         EdgeTts + decode_mp3 (afconvert)
  telephony.py   Dialer — MacDialer (FaceTime/Continuity), MockDialer
  session.py     CallSession — dial -> greeting -> listen/think/speak loop -> hang up
  doctor.py      environment checks
  cli.py         pickup {doctor,devices,say,call}
tests/           offline tests (FileIO + scripted components; no audio device needed)
docs/            ARCHITECTURE.md, SETUP.md, ROADMAP.md
```

## License

MIT — see `LICENSE`.

## Progress
Dated log: `docs/PROGRESS.md`. Offline end-to-end check: `pickup selftest`.
