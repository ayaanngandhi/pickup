# Setup — MacBook Pro (M1) as the call bridge

Everything here is one-time. `pickup doctor` tells you what is still missing.

## 1. The audio driver — BlackHole 2ch (needs admin)

BlackHole is a virtual audio device (installed into `/Library/Audio/Plug-Ins/HAL`).

1. Download `BlackHole 2ch` from https://existential.audio/blackhole/ (or the
   GitHub releases of `ExistentialAudio/BlackHole`).
2. Run the `.pkg` installer (admin password). Restart core audio if it does not
   show up: `sudo killall coreaudiod`.
3. Verify: System Settings → Sound, or `pickup devices` → a device named **BlackHole 2ch**.

Then create a **Multi-Output Device** (Audio MIDI Setup → + → Create Multi-Output
Device): tick **BlackHole 2ch** and **MacBook Pro Speakers**, order speakers first.
Set it as the sound output so both you and the bot can hear the call.

## 2. FaceTime / Continuity — "Calls on Other Devices"

- iPhone and Mac signed into the **same Apple ID**.
- iPhone: Settings → Apps → Phone → Calls on Other Devices → ON.
- Mac: FaceTime → Settings → General → **Calls from iPhone** ON, and
  "Default for calls" → FaceTime.
- In FaceTime's Video menu choose the microphone used for calls → **BlackHole 2ch**.
  (If FaceTime only offers system default: System Settings → Sound → Input → BlackHole 2ch
  during bot calls.)

## 3. Accessibility permission (for dial confirm + hang-up)

macOS always shows a confirmation banner for `tel://` URLs. `pickup` clicks it with
System Events, which requires Accessibility for the binary that runs AppleScript.

System Settings → Privacy & Security → Accessibility → **+** → add `/usr/bin/osascript`
(Cmd+Shift+G, type the path). Without it, use `pickup call --manual` — it opens the
banner and waits for you to press Enter once connected.

## 4. Install pickup

```bash
git clone https://github.com/ayaanngandhi/pickup.git ~/projects/pickup
cd ~/projects/pickup
~/.local/bin/python3.12 -m venv .venv
.venv/bin/pip install -e .
```

## 5. Config + keys

```bash
mkdir -p ~/.config/pickup
cp config.example.toml ~/.config/pickup/config.toml
cat > ~/.config/pickup/env <<'EOF'
GROQ_API_KEY=...
OPENCODE_GO_API_KEY=...
EOF
chmod 600 ~/.config/pickup/env
```

## 6. Check

```bash
.venv/bin/pickup doctor
.venv/bin/pickup devices
.venv/bin/python -m unittest discover -s tests -v     # offline tests
```

## 7. First real call

```bash
.venv/bin/pickup call +91XXXXXXXXXX --manual --max 120
```

Watch: FaceTime opens the call → confirm the banner (or just wait in `--manual`) →
the bot greets → talk to it → hang up. If the bot can't hear you, check FaceTime's
microphone (must be BlackHole) and the sound output (Multi-Output).

## Files

- config: `~/.config/pickup/config.toml` (or `./pickup.toml`)
- secrets: `~/.config/pickup/env` (KEY=VALUE, 0600)
- logs: stderr from the CLI (`pickup call` prints the transcript)
