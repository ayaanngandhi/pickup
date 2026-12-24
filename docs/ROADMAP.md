# Roadmap

v0.1 — the core loop (what exists now)
- [x] SoundDeviceIO / FileIO audio abstraction
- [x] energy VAD (endpointing)
- [x] Groq whisper STT, OpenAI-compatible LLM, edge-tts, afconvert mp3 decode
- [x] MacDialer (tel:// + confirm banner + hangup), MockDialer
- [x] CallSession loop + CLI + doctor + offline tests

Next
- [ ] **BlackHole + Multi-Output setup + first real call** (blocked on admin / Accessibility)
- [ ] **Barge-in / full duplex** — listen while the bot speaks. Start: keep listening in a
      second thread, interrupt TTS when caller energy crosses a threshold; then switch to
      a speech-to-speech model (Gemini 4 Live free tier) for natural turn-taking.
- [ ] **Incoming calls** — auto-answer whitelisted numbers (System Events Accept),
      reject-all default (personal number!).
- [ ] **Tool calls** — book the table mid-call: `set_goal()` + a tool JSON loop in
      ChatLlm; hang up when the goal is confirmed.
- [ ] **Streaming STT** — replace record-then-upload with a streaming session so STT
      runs while the caller is still talking.
- [ ] **DTMF** — send digits for IVR trees via the FaceTime keypad (UI scripting).
- [ ] **Call log** — JSONL per call (transcript, timings, tokens, cost) in
      `~/.config/pickup/calls/`.
- [ ] **Cost ledger** — per-minute estimate (STT ₹0.06 + LLM + TTS + line).
- [ ] **Warm TTS cache** — pre-synthesize fixed openers ("One moment.") to hide first-audio latency.
- [ ] **Auto-dial policy** — who may be called, when, with what script; consent notes.
- [ ] **Local fallback stack** — whisper.cpp / nemotron-streaming-en-0.6b, Kokoro TTS on the M1.
- [ ] **Ship the docs page** — HTML overview (Tablinum) for the non-technical reader.
