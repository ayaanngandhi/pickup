"""Offline tests: no audio device, no network, no API keys needed.

Run from the repo root:   .venv/bin/python -m unittest discover -s tests -v
"""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pickup.audio import FileIO, read_wav, to_wav_bytes, write_wav  # noqa: E402
from pickup.config import Config, load_config  # noqa: E402
from pickup.llm import ChatLlm, EchoLlm  # noqa: E402
from pickup.session import CallSession  # noqa: E402
from pickup.stt import ScriptedStt  # noqa: E402
from pickup.telephony import DialerError, MockDialer, normalize_number  # noqa: E402
from pickup.tts import SilentTts  # noqa: E402
from pickup.vad import Listener, rms  # noqa: E402

SR = 16000


def tone(seconds: float, freq: float = 440.0, amp: float = 0.2) -> np.ndarray:
    t = np.arange(int(seconds * SR), dtype=np.float32) / SR
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def silence(seconds: float) -> np.ndarray:
    return np.zeros(int(seconds * SR), dtype=np.float32)


class TestVad(unittest.TestCase):
    def _vad(self, **kw):
        c = Config().vad
        c.silence_s = kw.get("silence_s", 0.6)
        for k, v in kw.items():
            setattr(c, k, v)
        return c

    def test_one_utterance(self):
        audio = np.concatenate([silence(0.3), tone(1.0), silence(1.5)])
        io = FileIO(audio)
        utt = Listener(io, self._vad()).listen(timeout_s=5.0)
        self.assertIsNotNone(utt)
        dur = len(utt) / SR
        self.assertGreater(dur, 0.9)
        self.assertLess(dur, 1.7)
        self.assertGreater(rms(utt), 0.05)

    def test_timeout_returns_none(self):
        io = FileIO(silence(2.0))
        self.assertIsNone(Listener(io, self._vad()).listen(timeout_s=0.3))

    def test_short_click_is_ignored(self):
        audio = np.concatenate([silence(0.2), tone(0.06), silence(1.2), tone(1.0), silence(1.5)])
        io = FileIO(audio)
        utt = Listener(io, self._vad()).listen(timeout_s=5.0)
        self.assertIsNotNone(utt)
        self.assertGreater(len(utt) / SR, 0.85)  # the real utterance, not the 60 ms click


class TestPipeline(unittest.TestCase):
    def _cfg(self) -> Config:
        c = Config()
        c.stt.backend = "scripted"
        c.llm.backend = "echo"
        c.tts.backend = "silent"
        c.call.greeting = "Hello there."
        c.call.idle_hangup_s = 1.0
        c.call.listen_timeout_s = 2.0
        c.call.max_seconds = 60
        c.vad.silence_s = 0.6
        return c

    def test_two_turns_then_idle(self):
        caller = np.concatenate([silence(0.3), tone(1.0), silence(1.5), tone(1.0), silence(3.0)])
        audio = FileIO(caller, in_rate=SR, out_rate=24000)
        stt = ScriptedStt(["book a table for four at eight", "thank you, bye"])
        llm = EchoLlm()
        tts = SilentTts(24000)
        dialer = MockDialer()
        sess = CallSession(self._cfg(), audio=audio, stt=stt, llm=llm, tts=tts, dialer=dialer)
        res = sess.run(number=None, greeting="Hello there.")
        self.assertEqual([t.caller for t in res.turns], ["book a table for four at eight", "thank you, bye"])
        self.assertEqual(llm.seen, ["book a table for four at eight", "thank you, bye"])
        self.assertEqual(tts.spoken[0], "Hello there.")
        self.assertEqual(tts.spoken[1], "Got it: book a table for four at eight")
        self.assertEqual(res.end_reason, "idle")
        self.assertEqual(dialer.hangups, 0)  # no number -> no dial / no hangup
        self.assertTrue(audio.closed)
        self.assertGreater(len(audio.spoken), 0)

    def test_dials_and_hangs_up(self):
        caller = np.concatenate([tone(1.0), silence(2.5)])
        audio = FileIO(caller, in_rate=SR, out_rate=24000)
        dialer = MockDialer()
        sess = CallSession(self._cfg(), audio=audio, stt=ScriptedStt(["hi"]), llm=EchoLlm(),
                           tts=SilentTts(24000), dialer=dialer)
        res = sess.run(number="+919876543210", greeting=None)
        self.assertEqual(dialer.calls, ["+919876543210"])
        self.assertEqual(dialer.hangups, 1)
        self.assertEqual(len(res.turns), 1)

    def test_max_duration_stops_loop(self):
        cfg = self._cfg()
        cfg.call.max_seconds = 0.05
        audio = FileIO(silence(5.0), in_rate=SR, out_rate=24000)
        sess = CallSession(cfg, audio=audio, stt=ScriptedStt(["x"]), llm=EchoLlm(),
                           tts=SilentTts(24000), dialer=MockDialer())
        res = sess.run(number=None, greeting="hi")
        self.assertEqual(res.end_reason, "max_duration")


class TestTelephony(unittest.TestCase):
    def test_normalize_number(self):
        self.assertEqual(normalize_number("+91 98765 43210"), "+919876543210")
        self.assertEqual(normalize_number("+91-98765-43210"), "+919876543210")
        self.assertEqual(normalize_number("tel: +91 98765 43210"), "+919876543210")
        with self.assertRaises(DialerError):
            normalize_number("")
        with self.assertRaises(DialerError):
            normalize_number("123+45")


class TestConfigAndWav(unittest.TestCase):
    def test_toml_and_env_override(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "c.toml"
            p.write_text('[tts]\nvoice = "hi-IN-SwaraNeural"\n\n[call]\nmax_seconds = 42\n'
                         '[stt]\nlanguage = "hi"\n')
            os.environ["PICKUP_CALL_MAX_SECONDS"] = "99"
            try:
                cfg = load_config(p)
            finally:
                os.environ.pop("PICKUP_CALL_MAX_SECONDS", None)
            self.assertEqual(cfg.tts.voice, "hi-IN-SwaraNeural")
            self.assertEqual(cfg.stt.language, "hi")
            self.assertEqual(cfg.call.max_seconds, 99.0)  # env wins over file
            self.assertEqual(cfg.llm.model, "deepseek-v4.1-flash")  # default kept

    def test_wav_roundtrip(self):
        x = tone(0.25)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "a.wav"
            write_wav(p, x, SR)
            y, rate = read_wav(p)
            self.assertEqual(rate, SR)
            self.assertEqual(len(y), len(x))
            np.testing.assert_allclose(x, y, atol=1e-4)
        self.assertTrue(to_wav_bytes(x, SR).startswith(b"RIFF"))

    def test_hermes_session_config_and_env(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "c.toml"
            p.write_text('[llm]\nsession_id = "sess-from-toml"\n'
                         'model_options = { reasoning = { enabled = false } }\n')
            cfg = load_config(p)
            self.assertEqual(cfg.vad.silence_s, 0.5)
            self.assertEqual(cfg.llm.session_id, "sess-from-toml")
            self.assertEqual(cfg.llm.model_options, {"reasoning": {"enabled": False}})
            os.environ["PICKUP_LLM_SESSION_ID"] = "sess-from-env"
            try:
                cfg2 = load_config(p)
            finally:
                os.environ.pop("PICKUP_LLM_SESSION_ID", None)
            self.assertEqual(cfg2.llm.session_id, "sess-from-env")


class TestChatLlm(unittest.TestCase):
    def test_hermes_session_header_and_no_local_history(self):
        from unittest.mock import MagicMock, patch
        calls = []

        def fake_post(url, headers=None, json=None, timeout=None):
            calls.append((url, headers, json))
            resp = MagicMock()
            resp.status_code = 200
            resp.json.return_value = {"choices": [{"message": {"content": f"reply {len(calls)}"}}]}
            return resp

        llm = ChatLlm(
            "http://127.0.0.1:8642/v1", "k", "ayaan",
            system="short call mode",
            session_id="local-abc",
            model_options={"reasoning": {"enabled": False}},
        )
        with patch("pickup.llm.requests.post", side_effect=fake_post):
            r1 = llm.reply("first")
            r2 = llm.reply("second")
        self.assertEqual(r1, "reply 1")
        self.assertEqual(r2, "reply 2")
        self.assertEqual(len(calls), 2)
        for url, headers, body in calls:
            self.assertEqual(url, "http://127.0.0.1:8642/v1/chat/completions")
            self.assertEqual(headers["X-Hermes-Session-Id"], "local-abc")
            self.assertEqual(body["model_options"], {"reasoning": {"enabled": False}})
            # Only system + current user message, never prior turns
            self.assertEqual([m["role"] for m in body["messages"]], ["system", "user"])
        self.assertEqual(calls[1][2]["messages"][1]["content"], "second")
        self.assertEqual(llm.messages, [])

    def test_legacy_mode_keeps_local_history(self):
        from unittest.mock import MagicMock, patch
        calls = []

        def fake_post(url, headers=None, json=None, timeout=None):
            calls.append((url, headers, json))
            resp = MagicMock()
            resp.status_code = 200
            resp.json.return_value = {"choices": [{"message": {"content": f"reply {len(calls)}"}}]}
            return resp

        llm = ChatLlm("https://example.com/v1", "k", "m", system="sys")
        with patch("pickup.llm.requests.post", side_effect=fake_post):
            llm.reply("first")
            llm.reply("second")
        self.assertNotIn("X-Hermes-Session-Id", calls[0][1])
        self.assertNotIn("model_options", calls[0][2])
        self.assertEqual([m["role"] for m in calls[1][2]["messages"]],
                         ["system", "user", "assistant", "user"])


class TestTtsRegistryAndCli(unittest.TestCase):
    def test_registry_contains_all_candidates(self):
        from pickup.tts import TTS_BACKENDS, TTS_SPECS
        for key in ("edge", "kokoro", "kitten", "chatterbox", "f5",
                    "gemini_live_1", "gemini_live_duplex_1"):
            self.assertIn(key, TTS_BACKENDS)
            self.assertIn(key, TTS_SPECS)
        self.assertIn("silent", TTS_BACKENDS)

    def test_unavailable_worker_reports_gracefully(self):
        from pickup.session import build_tts
        from pickup.tts import TtsError, check_tts_backend

        cfg = Config()
        cfg.tts.backend = "kokoro"
        cfg.tts.worker_python = "/nonexistent/path/to/python"
        avail, reason = check_tts_backend("kokoro", worker_python=cfg.tts.worker_python)
        self.assertFalse(avail)
        self.assertIn("missing", reason)
        tts = build_tts(cfg)
        with self.assertRaises(TtsError):
            tts.synthesize("hello")

    def test_live_entries_report_missing_key(self):
        from pickup.session import build_tts
        from pickup.tts import TtsError, check_tts_backend

        prev = os.environ.pop("GEMINI_API_KEY", None)
        try:
            avail, reason = check_tts_backend("gemini_live_1")
            self.assertFalse(avail)
            self.assertIn("GEMINI_API_KEY", reason)
            cfg = Config()
            cfg.tts.backend = "gemini_live_1"
            tts = build_tts(cfg)
            with self.assertRaises(TtsError):
                tts.synthesize("hello")
        finally:
            if prev is not None:
                os.environ["GEMINI_API_KEY"] = prev

    def test_nvidia_llm_preset_build(self):
        from pickup.session import build_llm
        cfg = Config()
        cfg.llm.backend = "nvidia"
        prev = os.environ.get("NVIDIA_API_KEY")
        os.environ["NVIDIA_API_KEY"] = "test-nvapi-key"
        try:
            llm = build_llm(cfg)
            self.assertIsInstance(llm, ChatLlm)
            self.assertEqual(llm.base_url, "https://integrate.api.nvidia.com/v1")
            self.assertEqual(llm.model, "nvidia/nemotron-3.5-lightning-30b-a3b")
            self.assertEqual(llm.extra_body.get("chat_template_kwargs"), {"enable_thinking": False})
        finally:
            if prev is None:
                os.environ.pop("NVIDIA_API_KEY", None)
            else:
                os.environ["NVIDIA_API_KEY"] = prev

    def test_cli_voices_use_brains_and_selftest_offline(self):
        import io
        import json
        from contextlib import redirect_stdout
        from pickup.cli import main

        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "config.toml"
            cfg_path.write_text(
                '[tts]\nbackend = "edge"\nvoice = "en-IN-NeerjaNeural"\n'
                'worker_python = "/nonexistent/python"\n\n'
                '[llm]\nbackend = "openai_compat"\nmodel = "ayaan"\n'
            )
            # pickup voices --json
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main(["--config", str(cfg_path), "voices", "--json"])
            self.assertEqual(rc, 0)
            data = json.loads(buf.getvalue())
            self.assertEqual(data["current"], "edge")
            ids = [v["id"] for v in data["voices"]]
            self.assertEqual(
                ids,
                ["edge", "kokoro", "kitten", "chatterbox", "f5",
                 "gemini_live_1", "gemini_live_duplex_1"],
            )

            # pickup use kokoro
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main(["--config", str(cfg_path), "use", "kokoro"])
            self.assertEqual(rc, 0)
            cfg2 = load_config(cfg_path)
            self.assertEqual(cfg2.tts.backend, "kokoro")
            self.assertEqual(cfg2.tts.voice, "af_heart")
            self.assertEqual(cfg2.tts.voice_hi, "hf_alpha")

            # pickup brain nvidia
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main(["--config", str(cfg_path), "brain", "nvidia"])
            self.assertEqual(rc, 0)
            cfg3 = load_config(cfg_path)
            self.assertEqual(cfg3.llm.backend, "nvidia")
            self.assertEqual(cfg3.llm.model, "nvidia/nemotron-3.5-lightning-30b-a3b")
            self.assertEqual(cfg3.llm.api_key_env, "NVIDIA_API_KEY")

            # pickup selftest (offline default)
            out_wav = Path(tmp) / "out.wav"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main(["--config", str(cfg_path), "selftest", "--out", str(out_wav)])
            self.assertEqual(rc, 0)
            self.assertTrue(out_wav.exists())

            # pickup selftest --tts kokoro skips gracefully when worker missing
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main(["--config", str(cfg_path), "selftest", "--tts", "kokoro"])
            self.assertEqual(rc, 0)
            self.assertIn("SKIP", buf.getvalue())


class _FakeWs:
    """In-memory async WebSocket stub for offline GeminiLiveSession tests."""

    def __init__(self, incoming: list[dict | None]):
        self.sent: list[dict] = []
        self._incoming = list(incoming)
        self.closed = False

    async def send_json(self, obj: dict) -> None:
        self.sent.append(obj)

    async def receive_json(self) -> dict | None:
        import asyncio
        if self._incoming:
            item = self._incoming.pop(0)
            await asyncio.sleep(0.01)
            return item
        await asyncio.sleep(0.2)
        return None

    async def close(self) -> None:
        self.closed = True


class TestGeminiLive(unittest.TestCase):
    def test_availability_with_and_without_key(self):
        from pickup.llm import BRAIN_SPECS, brain_availability
        from pickup.tts import check_tts_backend

        prev = os.environ.pop("GEMINI_API_KEY", None)
        try:
            for bid in ("gemini_live_1", "gemini_live_duplex_1"):
                avail_t, reason_t = check_tts_backend(bid)
                self.assertFalse(avail_t)
                self.assertIn("GEMINI_API_KEY", reason_t)
                avail_b, reason_b = brain_availability(BRAIN_SPECS[bid])
                self.assertFalse(avail_b)
                self.assertIn("GEMINI_API_KEY", reason_b)

            os.environ["GEMINI_API_KEY"] = "test-key-123"
            for bid in ("gemini_live_1", "gemini_live_duplex_1"):
                avail_t, reason_t = check_tts_backend(bid)
                self.assertTrue(avail_t)
                self.assertEqual(reason_t, "ready")
                avail_b, reason_b = brain_availability(BRAIN_SPECS[bid])
                self.assertTrue(avail_b)
                self.assertEqual(reason_b, "ready")
        finally:
            if prev is None:
                os.environ.pop("GEMINI_API_KEY", None)
            else:
                os.environ["GEMINI_API_KEY"] = prev

    def test_duplex_session_audio_transcript_tool_and_hangup(self):
        import base64
        from pickup.live import LIVE_OUT_RATE

        pcm_out = (np.ones(480, dtype=np.float32) * 0.1 * 32767.0).astype("<i2").tobytes()
        pcm_b64 = base64.b64encode(pcm_out).decode("ascii")

        fake_ws = _FakeWs([
            {"event_type": "interaction.created", "interaction_id": "v1_test"},
            {"event_type": "output.audio.start", "stream_id": "out_0", "mime_type": f"audio/pcm;rate={LIVE_OUT_RATE}"},
            {"event_type": "output.audio.append", "stream_id": "out_0", "data": pcm_b64},
            {"event_type": "output.transcript.start", "transcript_id": "t_u", "source": "user"},
            {"event_type": "output.transcript.delta", "transcript_id": "t_u", "text": "Is Ayaan free at 5?"},
            {"event_type": "output.transcript.stop", "transcript_id": "t_u"},
            {
                "event_type": "function_call",
                "call_id": "fc_1",
                "name": "ask_toby",
                "arguments": {"question": "Is Ayaan free at 5?"},
            },
            {"event_type": "output.transcript.start", "transcript_id": "t_m", "source": "model"},
            {"event_type": "output.transcript.delta", "transcript_id": "t_m", "text": "Yes, Ayaan is free at 5."},
            {"event_type": "output.transcript.stop", "transcript_id": "t_m"},
        ])

        states = iter([("active", "00:01"), ("idle", "")])
        toby_calls: list[str] = []

        def fake_toby(q: str) -> str:
            toby_calls.append(q)
            return "Yes, Ayaan is free at 5 PM."

        cfg = Config()
        cfg.tts.backend = "gemini_live_duplex_1"
        cfg.call.max_seconds = 5.0
        cfg.call.idle_hangup_s = 5.0
        cfg.live.phone_poll_s = 0.05

        audio = FileIO(tone(0.5), in_rate=SR, out_rate=LIVE_OUT_RATE)
        dialer = MockDialer()

        prev = os.environ.get("GEMINI_API_KEY")
        os.environ["GEMINI_API_KEY"] = "test-key"
        try:
            sess = CallSession(
                cfg,
                audio=audio,
                dialer=dialer,
                live_ws_factory=lambda proto, key: fake_ws,
                live_toby_fn=fake_toby,
                phone_state_fn=lambda: next(states, ("idle", "")),
            )
            res = sess.run(number="+919876543210", greeting="Hello from Toby.")
        finally:
            if prev is None:
                os.environ.pop("GEMINI_API_KEY", None)
            else:
                os.environ["GEMINI_API_KEY"] = prev

        self.assertEqual(dialer.calls, ["+919876543210"])
        self.assertEqual(dialer.hangups, 1)
        self.assertTrue(audio.closed)
        self.assertTrue(fake_ws.closed)
        self.assertGreater(len(audio.spoken), 0)
        self.assertEqual(toby_calls, ["Is Ayaan free at 5?"])
        self.assertEqual(len(res.turns), 1)
        self.assertEqual(res.turns[0].caller, "Is Ayaan free at 5?")
        self.assertEqual(res.turns[0].bot, "Yes, Ayaan is free at 5.")
        # Check wire messages: interaction.create + input.audio.append + function_result
        self.assertEqual(fake_ws.sent[0]["event_type"], "interaction.create")
        self.assertEqual(fake_ws.sent[0]["model"], "gemini-live-duplex-1")
        self.assertFalse(fake_ws.sent[0]["store"])
        event_types = [m.get("event_type") for m in fake_ws.sent]
        self.assertIn("input.audio.append", event_types)
        self.assertIn("function_result", event_types)

    def test_bidi_session_setup_tool_and_go_away(self):
        import base64
        from pickup.live import LIVE_OUT_RATE

        pcm_out = (np.ones(480, dtype=np.float32) * 0.1 * 32767.0).astype("<i2").tobytes()
        pcm_b64 = base64.b64encode(pcm_out).decode("ascii")

        fake_ws = _FakeWs([
            {"setupComplete": {}},
            {
                "toolCall": {
                    "functionCalls": [
                        {"id": "c1", "name": "ask_toby", "args": {"question": "Where is Ayaan?"}}
                    ]
                }
            },
            {
                "serverContent": {
                    "inputTranscription": {"text": "Where is Ayaan?"},
                    "outputTranscription": {"text": "He is in a meeting."},
                    "modelTurn": {
                        "parts": [{"inlineData": {"mimeType": "audio/pcm;rate=24000", "data": pcm_b64}}]
                    },
                    "turnComplete": True,
                }
            },
            {"goAway": {"timeLeft": "0s"}},
        ])

        cfg = Config()
        cfg.llm.backend = "gemini_live_1"
        cfg.call.max_seconds = 5.0
        cfg.call.idle_hangup_s = 5.0

        audio = FileIO(tone(0.3), in_rate=SR, out_rate=LIVE_OUT_RATE)
        prev = os.environ.get("GEMINI_API_KEY")
        os.environ["GEMINI_API_KEY"] = "test-key"
        try:
            sess = CallSession(
                cfg,
                audio=audio,
                dialer=MockDialer(),
                live_ws_factory=lambda proto, key: fake_ws,
                live_toby_fn=lambda q: "In a meeting.",
            )
            res = sess.run(number=None, greeting="Hi, this is Toby.")
        finally:
            if prev is None:
                os.environ.pop("GEMINI_API_KEY", None)
            else:
                os.environ["GEMINI_API_KEY"] = prev

        self.assertEqual(res.end_reason, "go_away")
        self.assertGreater(len(audio.spoken), 0)
        self.assertEqual(len(res.turns), 1)
        self.assertEqual(res.turns[0].caller, "Where is Ayaan?")
        self.assertEqual(res.turns[0].bot, "He is in a meeting.")
        self.assertIn("setup", fake_ws.sent[0])
        self.assertEqual(fake_ws.sent[0]["setup"]["model"], "models/gemini-live-1")
        self.assertTrue(any("toolResponse" in m for m in fake_ws.sent))

    def test_query_toby_brain_sends_hermes_headers(self):
        from unittest.mock import MagicMock, patch
        from pickup.live import query_toby_brain

        calls = []

        def fake_post(url, headers=None, json=None, timeout=None):
            calls.append((url, headers, json))
            resp = MagicMock()
            resp.status_code = 200
            resp.json.return_value = {"choices": [{"message": {"content": "Tell them 6 PM works."}}]}
            return resp

        cfg = Config()
        cfg.llm.session_id = "pickup-live-test"
        prev = os.environ.get("HERMES_API_SERVER_KEY")
        os.environ["HERMES_API_SERVER_KEY"] = "hermes-secret"
        try:
            with patch("pickup.live.requests.post", side_effect=fake_post):
                ans = query_toby_brain(cfg, "Can Ayaan meet at 6?")
        finally:
            if prev is None:
                os.environ.pop("HERMES_API_SERVER_KEY", None)
            else:
                os.environ["HERMES_API_SERVER_KEY"] = prev

        self.assertEqual(ans, "Tell them 6 PM works.")
        self.assertEqual(len(calls), 1)
        url, headers, body = calls[0]
        self.assertEqual(url, "http://192.168.68.129:8642/v1/chat/completions")
        self.assertEqual(headers["Authorization"], "Bearer hermes-secret")
        self.assertEqual(headers["X-Hermes-Session-Id"], "pickup-live-test")
        self.assertEqual(body["model"], "ayaan")


if __name__ == "__main__":
    unittest.main()
