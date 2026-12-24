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
- [x] Dial / hang up via the macOS 27 Phone app (see below; older macOS: FaceTime + System Events)
- [x] `pickup doctor` diagnostics
- [x] `Pickup.app` — menu-bar app in /Applications (Call…, Self-test, Watch incoming calls, Quit)
- [x] `pickup watch` — incoming-call detection (Phone app AX via Hammerspoon) → Hermes agent turn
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

## Menu-bar app — `Pickup.app`

`bash scripts/build_app.sh` compiles `app/pickup_app.swift` with `swiftc` (no Xcode
needed — **pin `-target arm64-apple-macos14.0`** or the binary's minos is 28.0 and
LaunchServices refuses it with −10825) and installs `/Applications/Pickup.app`.
It shows a phone icon in the menu bar (top right): **Call a number…**, **Self-test**,
**Watch for incoming calls**, **Open log**, **Quit Pickup**. Calls are run by the
`pickup` CLI (which routes system audio to BlackHole for the call and restores after).

## Incoming calls — `pickup watch`

`pickup watch` polls Phone.app's Accessibility tree (`scripts/macos/phone_state.lua`
through Hammerspoon's `hs` CLI): `idle | confirm | active | incoming`. When the state
becomes `incoming` it POSTs to Hermes' OpenAI-compatible API server
(`incoming.hermes_url`, model `ayaan`, key env `HERMES_API_SERVER_KEY`) — that starts
an agent turn, i.e. the agent "sees" the ring. `pickup watch --once` prints the
current state. Alternatives if AX is unreliable: stream
`log stream --predicate 'process == "callservicesd"'` for TelephonyUtilities ring
events, or CallHistoryDB (TCC-protected, needs Full Disk Access).

## macOS 27 note: it's the Phone app, not FaceTime

`open tel://<number>` opens **Phone.app** (bundle `com.apple.mobilephone`), which
shows a "Click to Call" popover with a **Call** button. There is no AppleScript
dictionary and `/usr/bin/osascript` has no Accessibility permission by default — we
drive it through Hammerspoon's AX API instead (`scripts/macos/phone_confirm.lua`,
`phone_hangup.lua`, via `hs -c 'return dofile("…")'`). The call then runs on the
paired iPhone ("Using Your iPhone…"). Calls need:

- Hammerspoon running with Accessibility (it is, on this Mac)
- system default input/output pointed at BlackHole during the call (done by
  `CallSession`: `audio.get_default_devices()/set_default_devices()` via `hs`)
- BlackHole 2ch opened at 48 kHz and resampled in software (see `audio.py`)

## Layout

```
pickup/
  config.py      dataclass config, TOML file + PICKUP_* env overrides
  audio.py       AudioIO ABC, SoundDeviceIO, FileIO, wav helpers
  vad.py         Listener — energy-gated utterance endpointing
  stt.py         GroqStt (whisper-large-v3-turbo), ScriptedStt
  llm.py         ChatLlm (OpenAI-compatible), EchoLlm
  tts.py         EdgeTts + decode_mp3 (afconvert)
  telephony.py   Dialer — MacDialer (macOS 27 Phone app via Hammerspoon AX), MockDialer
  incoming.py    phone_state() + watch() — incoming-call detection → Hermes API server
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
