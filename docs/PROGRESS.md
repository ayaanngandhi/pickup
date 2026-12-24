# Progress log

## 2026-12-24 — v0.1.0, the core loop

**Built**
- Package `pickup` with config, audio (SoundDeviceIO / FileIO), VAD, Groq STT,
  OpenAI-compat LLM, edge-tts TTS (mp3 decode via afconvert), MacDialer
  (tel:// + confirm banner + hangup), CallSession, doctor, CLI.
- Repo public at https://github.com/ayaanngandhi/pickup (MIT).
- Deployed on the MacBook Pro M1: `.venv` (Python 3.12.14 via `~/.local/bin/python3.12`),
  `pip install -e .`, `~/.config/pickup/{config.toml,env}`.
- `pickup selftest` works on the Mac: fake caller TTS → VAD → Groq STT (0.44 s) →
  DeepSeek v4.1 Flash (1.33 s) → edge-tts → wav.
- `pickup doctor` on the Mac: ✅ python, deps, keys, afconvert; ❌ BlackHole missing;
  ⚠️ Accessibility for osascript not granted.

**Found along the way**
- opencode-go needs `x-opencode-session` + browser User-Agent → added `llm.headers`.
- edge-tts occasionally closes with 1006 → synthesize retries 3× with backoff.
- macOS provides ans `afconvert` → mp3→wav without ffmpeg.
- The BlackHole installer (0.7.1, sha256 57b540…dcf) sits at /tmp on the Mac; the
  osascript admin prompt returned -60007 (wrong password), Installer.app was opened
  instead for a manual click-through.

**Blocked on (Ayaan, one-time, on the Mac)**
1. BlackHole 2ch install (Installer window is open / `bash scripts/install_blackhole.sh`).
2. Accessibility: System Settings → Privacy & Security → Accessibility → + → /usr/bin/osascript.
3. FaceTime settings: Calls from iPhone ON; FaceTime mic → BlackHole 2ch;
   output → Multi-Output Device (BlackHole + speakers).
4. Then: `pickup call +91XXXXXXXXXX --manual` (first call) → drop `--manual`.

## 2026-12-24 — v0.2.0: Pickup.app + macOS 27 Phone path + incoming watch

**What changed since v0.1**
- **macOS 27 replaced FaceTime with Phone.app**: `open tel://<number>` opens Phone.app
  (com.apple.mobilephone) which shows a "Click to Call" popover. Our dialer now drives it
  through Hammerspoon's AX (`scripts/macos/phone_confirm.lua` / `phone_hangup.lua`), since
  `/usr/bin/osascript` has no Accessibility. Dial verified: `dial OK in 2.6s`,
  call panel shows "Using Your iPhone…".
- **Audio routing**: during a call, system default input/output are switched to
  BlackHole 2ch via `hs.audiodevice` (`audio.get_default_devices/set_default_devices`) and
  restored afterwards. `SoundDeviceIO` opens BlackHole at 48 kHz and resamples to 16k/24k.
- **`Pickup.app`**: menu-bar app (AppKit, no Xcode) in /Applications — phone icon top right,
  menu: Call a number…, Self-test, Watch for incoming calls, Open log, Quit Pickup.
  Build via `scripts/build_app.sh`. Gotcha: pin `-target arm64-apple-macos14.0` — without
  it swiftc's minos 28.0 makes LaunchServices fail with −10825 (kLSIncompatibleSystemVersionErr).
- **Incoming calls**: `pickup watch` polls Phone.app AX state (idle|confirm|active|incoming)
  via `phone_state.lua`; on `incoming` it POSTs to Hermes API server (model `ayaan`),
  which starts an agent turn. Verified the notify leg: Mac → 192.168.68.129:8642 → reply "ACK".
  (Live inbound ring not yet exercised — needs a real incoming call.)
- Hermes `agent.max_turns` bumped 80 → 200.

## 2026-12-24 17:15 — the real-call audio bug (fixed)

Root causes of "call connected but nobody could hear anything":
1. **No Microphone TCC for the ssh-spawned python** — macOS returns silence for every input device (even BlackHole). Fixed by
   running calls through `Pickup.app` (`pickup://call?number=…&greeting=…&system=…`), which has mic permission
   (AVCaptureDevice.requestAccess); child inherits its TCC identity. `pickup mic-test` (BlackHole loopback) → peak 0.300.
2. **Phone.app has its own Audio menu** (Microphone / Output, each with "Use System Setting" + devices) —
   pinned both to BlackHole 2ch via AX (checkmarks ✓). "Use System Setting" did not follow our default switch.
3. `phone_hangup.lua` — the in-call button is **"Leave"** (not End); state `active` now also from "Using Your iPhone"/Leave.
4. `say()` was deaf for ~2×dur after each line (sleep(dur) + drain(dur)) → the caller's reply got thrown away.
   Now a drain thread discards our BlackHole echo *during* playback, then a 0.35 s tail; back to listening right after.

**Echo test line (no Indian carrier line exists — searched):** +1 858 676 3046 (delayed echo, ISD).
Full loop verified: TTS → BlackHole → Phone mic → echo → BlackHole capture → Groq STT → LLM → TTS.
`pickup://listen-test` / `pickup://mic-test` URL actions added for checks.

**Mom call 17:14:** greeting heard, caller turn "Beep." captured, bot replied, 63.2 s, 1 turn.

**Still open**
- Real end-to-end call with audio (needs a number that answers; self-call only).
- Incoming detection is heuristic AX text matching; validate on a real incoming call.
- App is launched manually (`open /Applications/Pickup.app`) — not yet a Login Item.
