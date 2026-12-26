# Providers — Gemini Live & OpenAI-Compatible Endpoints

`pickup` is designed around **Google Gemini Live** as its primary speech-to-speech
provider, while keeping the brain (`[llm]`) and `ask_toby` helper completely open to
**any OpenAI-compatible `/v1/chat/completions` endpoint**.

---

## 1. Primary Provider: Google Gemini Live (S2S)

Gemini Live handles listening, reasoning, interruption/barge-in, tool calling, and
speech synthesis in a single WebSocket stream — dramatically lower latency than
chained STT → LLM → TTS.

### Supported modes

| Backend ID | Protocol | Model | Config |
|---|---|---|---|
| `gemini_live_1` | `BidiGenerateContent` WebSocket | `models/gemini-live-1` | `tts.backend = "gemini_live_1"` (or `llm.backend`) |
| `gemini_live_duplex_1` | Live Interactions WebSocket (full-duplex) | `gemini-live-duplex-1` | `tts.backend = "gemini_live_duplex_1"` |

Switch via CLI or `Pickup.app` menu:

```bash
pickup use gemini_live_1
# or
pickup use gemini_live_duplex_1
```

### Voice configuration

The default voice for all Google Gemini Live requests is **`Rami`**:

```toml
[live]
voice = "Rami"           # used by gemini_live_1 (BidiGenerateContent)
duplex_voice = "Rami"    # used by gemini_live_duplex_1 (Interactions Live)
language = "en-US"
```

### Duplex barge-in (`gemini_live_duplex_1`)

Unlike `gemini_live_1` (`BidiGenerateContent`), which emits `serverContent.interrupted`
(or `output.interrupted` on Live Interactions) when the caller interrupts, Google's
official `gemini-live-duplex-1` documentation specifies that:

- `gemini-live-duplex-1` **intentionally omits `output.interrupted`** and does not
  support manual VAD (`vad_mode: "manual"`), custom VAD knobs, or a per-reply cancel
  event (`interaction.cancel` terminates the entire session; `input.audio.stop`
  stalls inference).
- It streams 24 kHz output audio faster than real time (~2–3 s lead), so queued
  local playback buffers will otherwise keep playing the old reply even after the
  model has heard the caller.

To match `gemini_live_1`'s crisp barge-in on phone calls, `pickup/live.py` handles
`output.interrupted` if ever emitted **and** runs a client-side barge-in fallback in
the duplex branch (active only while bot audio is playing):

```toml
[live]
duplex_barge_in = true           # client-side barge-in for gemini_live_duplex_1
duplex_barge_in_energy = 0.0     # RMS threshold; 0.0 reuses [vad].energy (0.004)
duplex_barge_in_min_s = 0.2      # consecutive voiced caller speech (s) before cutting
```

When triggered during bot playback, `pickup` immediately clears the playback queue
and suppresses remaining `output.audio.append` chunks of the interrupted reply until
the next stream/transcript/turn boundary, while continuously streaming the caller's
speech via `input.audio.append` so the model answers it next.

### Multi-key rotation pool (`GEMINI_API_KEYS`)

Free and low-tier Gemini API keys have daily request limits (RPD) and per-minute
limits (RPM). To avoid interrupting calls when a key hits quota, put multiple keys
in `~/.config/pickup/env` as a comma-separated list:

```bash
# ~/.config/pickup/env (chmod 600)
GEMINI_API_KEYS=key_1,key_2,key_3,key_4
GEMINI_API_KEY=key_1   # optional single-key fallback (deduplicated automatically)
```

How rotation and expiry tracking work (`pickup/keys.py`):

1. **Selection**: `GeminiLiveSession` always picks the first healthy
   (non-exhausted) key in `GEMINI_API_KEYS`.
2. **Exhaustion detection**: HTTP `429`, `RESOURCE_EXHAUSTED`,
   `rate_limit_exceeded`, or `quota` errors trigger exhaustion tracking.
3. **Reset window calculation**:
   - If the error includes a retry duration (e.g. `retry in 15h8m16s`,
     `retry after 45m`, or `retry-after: 120`), `exhausted_until = now + delta`.
   - If the error mentions a per-minute limit (`RPM` / `TPM` / `per-minute`),
     `exhausted_until = now + 60s`.
   - Otherwise (daily RPD exhaustion), `exhausted_until` defaults to the **next
     midnight Pacific (`America/Los_Angeles`)** when Google resets daily quotas.
4. **Persistence**: state is saved to `~/.config/pickup/key_state.json`
   (configurable via `[live] key_state_file` or `PICKUP_KEY_STATE_FILE`), keyed by a
   SHA-256 fingerprint. **Raw API keys are never written to `key_state.json`, logs,
   or CLI/menu output.**
5. **Bounded retry**: on a quota error during connect, setup handshake, or mid-call,
   `GeminiLiveSession` marks that key exhausted and rotates to the next untried
   healthy key (at most once per key). If every key in the pool is exhausted, it
   fails with a clear message naming the earliest reopen time.

Inspect key health from the CLI or `Pickup.app` (**Keys ▸** submenu):

```bash
pickup keys
# Google Gemini (4/5 ok)
#  * AIzaSy…bPsc  ok
#    AQ.Ab8…b-TQ  exhausted · reopens in 2h 15m

pickup keys --json
```

Reopen countdowns show minutes when under 60 minutes (e.g. `45m`) and hours +
minutes otherwise (e.g. `2h 15m`).

---

## 2. Any OpenAI-Compatible Endpoint (`[llm]`)

When running the classic `STT → LLM → TTS` pipeline (or configuring the `ask_toby`
tool / `pickup watch` notifier), `pickup` uses `ChatLlm` (`pickup/llm.py`), which
speaks standard OpenAI `/v1/chat/completions`.

Set `llm.backend = "openai_compat"` (and a non-Live `tts.backend` such as `"edge"`
or `"kokoro"`), then configure `base_url`, `model`, and `api_key_env`:

### Ollama (local, no API key required)

```toml
[llm]
backend = "openai_compat"
base_url = "http://127.0.0.1:11434/v1"
model = "llama3.2"
api_key_env = ""          # empty = omit Authorization header

[tts]
backend = "edge"
```

### vLLM / LM Studio / LocalAI

```toml
[llm]
backend = "openai_compat"
base_url = "http://127.0.0.1:8000/v1"
model = "Qwen/Qwen2.5-7B-Instruct"
api_key_env = "OPENAI_API_KEY"   # or "" if auth is disabled
```

### OpenRouter

```toml
[llm]
backend = "openai_compat"
base_url = "https://openrouter.ai/api/v1"
model = "anthropic/claude-3.5-haiku"
api_key_env = "OPENROUTER_API_KEY"

[llm.headers]
"HTTP-Referer" = "https://github.com/ayaanngandhi/pickup"
"X-Title" = "pickup"
```

### NVIDIA NIM

Use the built-in `nvidia` preset (`pickup brain nvidia`) or configure manually:

```toml
[llm]
backend = "nvidia"
base_url = "https://integrate.api.nvidia.com/v1"
model = "nvidia/nemotron-3.5-lightning-30b-a3b"
api_key_env = "NVIDIA_API_KEY"
extra_body = { chat_template_kwargs = { enable_thinking = false } }
```

### Stateful OpenAI-compatible gateway (e.g. Hermes)

If your gateway supports server-side conversation sessions via
`X-Hermes-Session-Id`, set `session_id` (or pass `--session` to `pickup call`):

```toml
[llm]
backend = "openai_compat"
base_url = "http://<your-host>:8642/v1"
model = "your-model"
api_key_env = "HERMES_API_SERVER_KEY"
session_id = "my-session-id"
model_options = { reasoning = { enabled = false } }
```

When `session_id` is non-empty, `ChatLlm` sends `X-Hermes-Session-Id` and omits
local rolling history so the gateway owns session state.

---

## 3. Adding a new key-pool provider

`pickup/keys.py` maps provider IDs to `(list_env, single_env)` via
`PROVIDER_KEY_SPECS`. Built-in providers:

- `gemini`: `GEMINI_API_KEYS` / `GEMINI_API_KEY`
- `groq`: `GROQ_API_KEYS` / `GROQ_API_KEY`
- `nvidia`: `NVIDIA_API_KEYS` / `NVIDIA_API_KEY`
- `openai`: `OPENAI_API_KEYS` / `OPENAI_API_KEY`

Any configured provider automatically appears in `pickup keys [--json]` and the
**Keys ▸** submenu in `Pickup.app`.
