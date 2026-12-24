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
