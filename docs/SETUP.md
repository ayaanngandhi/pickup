# Setup — Fresh Mac as a Pickup Call Bridge

This guide walks through setting up `pickup` from scratch on any Apple Silicon or
Intel Mac running macOS 14+. Everything is configurable via
`~/.config/pickup/config.toml` and `~/.config/pickup/env`.

---

## 1. Python environment & install

Requires Python 3.11+.

```bash
git clone https://github.com/ayaanngandhi/pickup.git ~/projects/pickup
cd ~/projects/pickup
python3 -m venv .venv
.venv/bin/pip install -e .
```

Verify the offline test suite (uses mocks — no phone calls, no API quota):

```bash
.venv/bin/python -m unittest discover -s tests -v
```

---

## 2. Virtual audio drivers (`CallBridgeMic` / `CallBridgeSpk`)

To avoid loopback echo between caller speech and bot speech, `pickup` uses two
virtual 2-channel CoreAudio devices (built from BlackHole or equivalent HAL
drivers installed in `/Library/Audio/Plug-Ins/HAL`):

- **`CallBridgeSpk 2ch`** — Phone.app outputs the caller's voice here → `pickup` reads it as `audio.input_device`.
- **`CallBridgeMic 2ch`** — `pickup` writes its voice here (`audio.output_device`) → Phone.app uses it as the call microphone.

(A single `BlackHole 2ch` device also works in half-duplex pipeline mode, but
separate `CallBridgeMic` + `CallBridgeSpk` devices are strongly recommended for
full-duplex Gemini Live.)

After installing the HAL drivers:

```bash
sudo killall coreaudiod
.venv/bin/pickup devices
```

Confirm both `CallBridgeSpk 2ch` and `CallBridgeMic 2ch` appear in `pickup devices`.

---

## 3. iPhone Continuity & Phone.app routing

1. Sign your iPhone and Mac into the **same Apple ID** on the same Wi-Fi network.
2. On iPhone: **Settings → Apps → Phone → Calls on Other Devices → ON** (enable your Mac).
3. On Mac: **FaceTime → Settings → General → Calls from iPhone → ON**.
4. Install **Hammerspoon** (`/Applications/Hammerspoon.app`) and grant it
   **System Settings → Privacy & Security → Accessibility**. `pickup` uses
   Hammerspoon's `hs` CLI (`scripts/macos/phone_*.lua`) to read Phone.app's call
   state (`idle | confirm | active | incoming`), click the `tel://` confirmation
   button, route system default audio devices for the duration of a call, and hang
   up cleanly.
   - Without Accessibility automation, pass `--manual` to `pickup call` to confirm
     the macOS call banner by hand.

During a call, `CallSession` automatically switches macOS default input/output to
`audio.output_device` / `audio.input_device` (when `audio.route_system_default = true`)
and restores your previous audio devices in `finally` when the call ends.

---

## 4. Configuration (`config.toml`) and secrets (`env`)

Create the config directory and copy the example file:

```bash
mkdir -p ~/.config/pickup
cp config.example.toml ~/.config/pickup/config.toml
```

Create `~/.config/pickup/env` (`chmod 600`) with your provider keys.
**Gemini Live** is the primary provider and supports a comma-separated key pool for
automatic rotation when daily quota (RPD) is exhausted:

```bash
cat > ~/.config/pickup/env <<'EOF'
# Primary provider: Gemini Live (comma-separated rotation pool + single-key fallback)
GEMINI_API_KEYS=your_first_gemini_key,your_second_gemini_key
GEMINI_API_KEY=your_first_gemini_key

# Optional: only needed for classic STT -> LLM -> TTS pipeline
GROQ_API_KEY=gsk_...
OPENAI_API_KEY=sk-...

# Optional: NVIDIA NIM preset or external agent gateway (ask_toby / incoming watch)
NVIDIA_API_KEY=nvapi-...
HERMES_API_SERVER_KEY=...
EOF
chmod 600 ~/.config/pickup/env
```

Key config sections in `~/.config/pickup/config.toml`:
- `[audio]` — `input_device`, `output_device`, `in_rate` (16000), `out_rate` (24000).
- `[live]` — `voice = "Jori"`, `duplex_voice = "Jori"`, `key_state_file`, `toby_url`, `toby_model`.
- `[llm]` & `[tts]` — set both to `"gemini_live_1"` (or `"gemini_live_duplex_1"`) for Gemini Live S2S, or set `[llm] backend = "openai_compat"` + `[tts] backend = "edge"` for the classic pipeline. See [`docs/PROVIDERS.md`](PROVIDERS.md).
- `[calllog]` — `local_dir` (default `~/Library/Logs/pickup/calls`), optional `dir` or `nas_url` for SMB archival.

Every config option can also be overridden at runtime with `PICKUP_<SECTION>_<KEY>`
(for example `PICKUP_LIVE_VOICE=Jori` or `PICKUP_CALL_MAX_SECONDS=180`).

---

## 5. Build and launch `Pickup.app` (menu-bar app)

Requires macOS Command Line Tools (`swiftc`), no Xcode needed:

```bash
bash scripts/build_app.sh
open /Applications/Pickup.app
```

`build_app.sh` embeds your repo path (`PickupDir` / `PickupBin`) into
`Pickup.app/Contents/Info.plist`, compiles `app/pickup_app.swift`, ad-hoc signs the
bundle, and installs it to `/Applications/Pickup.app` (or `~/Applications/Pickup.app`
if `/Applications` is not writable).

On first launch, grant Microphone permission when prompted (CoreAudio capture from
`CallBridgeSpk` requires mic TCC). The menu bar icon gives you:
- **Call a number…** / **Self-test (offline)** / **Watch for incoming calls**
- **TTS voice ▸** — switch between Edge, local TTS workers, and Gemini Live modes
- **Brain ▸** — switch between Gemini Live and OpenAI-compatible presets
- **Keys ▸** — live status of every API key grouped by provider (healthy vs exhausted with reopen countdown)
- **Open log** (`~/Library/Logs/Pickup.log`)

---

## 6. Verify with `pickup doctor` and run your first call

```bash
.venv/bin/pickup doctor
.venv/bin/pickup keys
.venv/bin/pickup selftest
```

When everything is green, place a test call:

```bash
.venv/bin/pickup call +15551234567 --task "Say hello, confirm you can hear them, and say goodbye." --max 90
```

`pickup` will dial, wait until the call is actually picked up (timer appears in
Phone.app), start recording + connect to Gemini Live, greet the caller, and hang up
cleanly at the end. Check the recorded folder with:

```bash
.venv/bin/pickup calls
```
