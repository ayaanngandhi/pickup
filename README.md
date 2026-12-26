# pickup

**An open-source AI phone-call pipeline for macOS.** Your Mac acts as the audio
bridge for your iPhone's cellular line via Continuity ("Calls on Other Devices"):
`pickup` dials, waits until the call is actually picked up, runs a real-time voice
conversation, records the call, and hangs up cleanly.

Nothing in this repository is tied to a single machine or host — every device name,
endpoint URL, model, voice, key pool, and storage path is driven by
`~/.config/pickup/config.toml`, `~/.config/pickup/env`, or `PICKUP_*` environment
variables.

```
                      macOS (pickup runs here)
   +---------------------------------------------------------------+
   |  Phone.app  <-- CallBridgeSpk / CallBridgeMic -->  pickup     |
   |      |                                                |       |
   |      | Continuity call via iPhone SIM                 |       |
   +------|------------------------------------------------|-------+
          v                                                v
     iPhone SIM  ---cellular call--->  Caller      Gemini Live S2S (primary)
                                                   or STT -> OpenAI-compat LLM -> TTS
```

## Key features

- **Primary provider: Gemini Live S2S** — `gemini_live_1` (BidiGenerateContent) and
  `gemini_live_duplex_1` (Live Interactions full-duplex), default voice **`Rami`**,
  with built-in `ask_toby` and `end_call` tool support.
- **Multi-key rotation pool (`pickup keys`)** — configure `GEMINI_API_KEYS` as a
  comma-separated list; on HTTP 429 / `RESOURCE_EXHAUSTED`, `pickup` marks the key
  exhausted with its reset window (parsed retry hint, 60s for RPM, or next midnight
  Pacific for RPD) and rotates automatically.
- **Any OpenAI-compatible LLM** — for the classic `STT → LLM → TTS` pipeline (or
  the `ask_toby` helper), point `[llm]` at Ollama, vLLM, OpenRouter, NVIDIA NIM,
  LiteLLM, or any `/v1/chat/completions` endpoint.
- **Pickup-only activation & recording** — the voice model and `CallLogger` start
  only after the call is answered (no wasted quota or empty folders on unanswered
  calls). Recording spans pickup → hangup into a single mixed 24 kHz `call.wav`.
- **Menu-bar app (`Pickup.app`)** — switch TTS/Live voice, Brain preset, inspect
  API **Keys ▸** (grouped by provider with reopen countdowns), start calls, and
  watch for incoming calls.

## Quick start

```bash
# macOS, Python 3.11+
python3 -m venv .venv
.venv/bin/pip install -e .

mkdir -p ~/.config/pickup
cp config.example.toml ~/.config/pickup/config.toml
cat > ~/.config/pickup/env <<'EOF'
GEMINI_API_KEYS=your_key_1,your_key_2
EOF
chmod 600 ~/.config/pickup/env

.venv/bin/pickup doctor            # check Python, audio devices, keys, permissions
.venv/bin/pickup keys              # inspect key pool & quota status
.venv/bin/pickup devices           # list CoreAudio devices
.venv/bin/pickup selftest          # offline end-to-end test (no network, no call)
.venv/bin/pickup call +15551234567 --task "Ask if they have a table for 4 at 8 PM."
```

## Documentation

- [**`docs/SETUP.md`**](docs/SETUP.md) — full fresh-Mac setup (venv, CallBridge virtual audio drivers, Phone.app routing, config & env, `Pickup.app` build, `pickup doctor`)
- [**`docs/ARCHITECTURE.md`**](docs/ARCHITECTURE.md) — system design, Gemini Live vs classic pipeline, pickup-only lifecycle, tools (`ask_toby`, `end_call`), single-file `call.wav` call logs, key ring, and `Pickup.app`
- [**`docs/PROVIDERS.md`**](docs/PROVIDERS.md) — Gemini Live setup, voice `Rami`, key-ring rotation & expiry semantics, and examples for any OpenAI-compatible endpoint (Ollama, vLLM, OpenRouter, NVIDIA NIM, Hermes)
- [**`docs/ROADMAP.md`**](docs/ROADMAP.md) & [**`docs/PROGRESS.md`**](docs/PROGRESS.md) — roadmap and development log

## CLI overview

```bash
pickup doctor                      # environment & key-pool checks
pickup keys [--json]               # provider key status & reopen countdowns
pickup voices [--json] [--test]    # list TTS / Gemini Live backends
pickup use <id>                    # switch active TTS / Live backend
pickup brains [--json]             # list LLM / Live brain presets
pickup brain <id>                  # switch active brain preset
pickup call <number> [--task ...]  # dial & run a call (starts model on pickup)
pickup calls [--json]              # list recorded call folders
pickup sync-calls                  # sync local fallback call logs to NAS
pickup watch [--once]              # watch Phone.app for incoming calls
pickup selftest                    # offline loop test (no network / no quota)
```

## License

MIT — see [LICENSE](LICENSE).
