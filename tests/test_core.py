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
        c.calllog.enabled = False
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
            self.assertEqual(cfg.llm.model, "llama3.2")  # default kept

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
        prev_list = os.environ.pop("GEMINI_API_KEYS", None)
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
            if prev_list is not None:
                os.environ["GEMINI_API_KEYS"] = prev_list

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
            calllog_dir = Path(tmp) / "calllogs"
            cfg_path.write_text(
                '[tts]\nbackend = "edge"\nvoice = "en-IN-PrabhatNeural"\n'
                'worker_python = "/nonexistent/python"\n\n'
                '[llm]\nbackend = "openai_compat"\nmodel = "ayaan"\n\n'
                f'[calllog]\ndir = "{calllog_dir}"\n'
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
            self.assertIn("call log ->", buf.getvalue())
            self.assertEqual(len(list(calllog_dir.iterdir())), 1)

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
        prev_list = os.environ.pop("GEMINI_API_KEYS", None)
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
            if prev_list is None:
                os.environ.pop("GEMINI_API_KEYS", None)
            else:
                os.environ["GEMINI_API_KEYS"] = prev_list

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
        cfg.calllog.enabled = False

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
        cfg.calllog.enabled = False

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
        self.assertEqual(url, "http://127.0.0.1:8642/v1/chat/completions")
        self.assertEqual(headers["Authorization"], "Bearer hermes-secret")
        self.assertEqual(headers["X-Hermes-Session-Id"], "pickup-live-test")
        self.assertEqual(body["model"], "default")


class TestTaskBriefMaleVoiceAndCallLog(unittest.TestCase):
    def test_male_voice_defaults(self):
        from pickup.live import _bidi_setup_payload, _interactions_create_payload
        from pickup.tts import TTS_SPECS

        cfg = Config()
        self.assertEqual(cfg.live.voice, "Rami")
        self.assertEqual(cfg.live.duplex_voice, "Rami")
        self.assertEqual(cfg.tts.voice, "en-IN-PrabhatNeural")
        self.assertEqual(cfg.tts.voice_hi, "hi-IN-MadhurNeural")
        self.assertEqual(TTS_SPECS["edge"].default_voice, "en-IN-PrabhatNeural")
        self.assertEqual(TTS_SPECS["edge"].default_voice_hi, "hi-IN-MadhurNeural")
        self.assertEqual(TTS_SPECS["gemini_live_1"].default_voice, "Rami")
        self.assertEqual(TTS_SPECS["gemini_live_duplex_1"].default_voice, "Rami")

        bidi = _bidi_setup_payload(cfg, "models/gemini-live-1")
        self.assertEqual(
            bidi["setup"]["generationConfig"]["speechConfig"]["voiceConfig"]["prebuiltVoiceConfig"]["voiceName"],
            "Rami",
        )
        duplex = _interactions_create_payload(cfg, "gemini-live-duplex-1")
        self.assertEqual(duplex["generation_config"]["speech_config"][0]["voice"], "Rami")

    def test_session_binding_priority_and_env(self):
        from pickup.live import resolve_toby_session_id

        cfg = Config()
        self.assertEqual(resolve_toby_session_id(cfg), "pickup-live")
        cfg.llm.session_id = "llm-sess"
        self.assertEqual(resolve_toby_session_id(cfg), "llm-sess")
        cfg.live.toby_session_id = "live-sess"
        self.assertEqual(resolve_toby_session_id(cfg), "live-sess")
        cfg.call.session = "call-sess"
        self.assertEqual(resolve_toby_session_id(cfg), "call-sess")
        self.assertEqual(resolve_toby_session_id(cfg, "explicit-sess"), "explicit-sess")

        with tempfile.TemporaryDirectory() as tmp:
            tf = Path(tmp) / "task.md"
            tf.write_text("Ask if the restaurant is pet-friendly.", encoding="utf-8")
            os.environ["PICKUP_CALL_TASK_FILE"] = str(tf)
            os.environ["PICKUP_CALL_SESSION"] = "local-thread-99"
            try:
                loaded = load_config(None)
            finally:
                os.environ.pop("PICKUP_CALL_TASK_FILE", None)
                os.environ.pop("PICKUP_CALL_SESSION", None)
            self.assertEqual(loaded.call.task_file, str(tf))
            self.assertEqual(loaded.call.session, "local-thread-99")

    def test_live_task_brief_and_calllog_folder(self):
        import base64
        import json
        from pickup.live import LIVE_OUT_RATE

        pcm_out = (np.ones(480, dtype=np.float32) * 0.1 * 32767.0).astype("<i2").tobytes()
        pcm_b64 = base64.b64encode(pcm_out).decode("ascii")

        fake_ws = _FakeWs([
            {"setupComplete": {}},
            {
                "toolCall": {
                    "functionCalls": [
                        {"id": "c1", "name": "ask_toby", "args": {"question": "What breed is Coco?"}}
                    ]
                }
            },
            {
                "serverContent": {
                    "inputTranscription": {"text": "Yes, small dogs are welcome on the patio."},
                    "outputTranscription": {"text": "Great, thank you so much!"},
                    "modelTurn": {
                        "parts": [{"inlineData": {"mimeType": "audio/pcm;rate=24000", "data": pcm_b64}}]
                    },
                    "turnComplete": True,
                }
            },
            {"goAway": {"timeLeft": "0s"}},
        ])

        with tempfile.TemporaryDirectory() as tmp:
            task_path = Path(tmp) / "demo.md"
            task_path.write_text("DEMO TASK: ask whether the restaurant is pet-friendly.", encoding="utf-8")
            log_root = Path(tmp) / "nas-calls"

            cfg = Config()
            cfg.llm.backend = "gemini_live_1"
            cfg.call.max_seconds = 5.0
            cfg.call.idle_hangup_s = 5.0
            cfg.call.task_file = str(task_path)
            cfg.call.session = "local-thread-demo"
            cfg.calllog.dir = str(log_root)

            audio = FileIO(tone(0.3), in_rate=SR, out_rate=LIVE_OUT_RATE)
            prev = os.environ.get("GEMINI_API_KEY")
            os.environ["GEMINI_API_KEY"] = "test-key"
            try:
                sess = CallSession(
                    cfg,
                    audio=audio,
                    dialer=MockDialer(),
                    live_ws_factory=lambda proto, key: fake_ws,
                    live_toby_fn=lambda q: "Coco is a Shih Tzu puppy.",
                )
                res = sess.run(number="+919876543210", greeting="")
            finally:
                if prev is None:
                    os.environ.pop("GEMINI_API_KEY", None)
                else:
                    os.environ["GEMINI_API_KEY"] = prev

            # Verify system instruction got CALL BRIEFING and bidi sent kickoff turn
            sys_text = fake_ws.sent[0]["setup"]["systemInstruction"]["parts"][0]["text"]
            self.assertIn("CALL BRIEFING:", sys_text)
            self.assertIn("pet-friendly", sys_text)
            self.assertTrue(any("clientContent" in m for m in fake_ws.sent))

            # Verify call log folder contents (single mixed call.wav, no legacy caller.wav/bot.wav)
            self.assertTrue(res.log_dir)
            folder = Path(res.log_dir)
            self.assertTrue(folder.is_dir())
            self.assertIn("_919876543210", folder.name)
            for fname in ("call.wav", "transcript.txt", "meta.json", "call.log"):
                self.assertTrue((folder / fname).is_file(), f"missing {fname}")
            self.assertFalse((folder / "caller.wav").exists())
            self.assertFalse((folder / "bot.wav").exists())

            mix_samples, mix_rate = read_wav(folder / "call.wav")
            self.assertEqual(mix_rate, 24000)
            self.assertGreater(len(mix_samples), 0)

            transcript = (folder / "transcript.txt").read_text(encoding="utf-8")
            self.assertIn("ask_toby: Q: What breed is Coco?", transcript)
            self.assertIn("ask_toby: A: Coco is a Shih Tzu puppy.", transcript)
            self.assertIn("caller: Yes, small dogs are welcome on the patio.", transcript)
            self.assertIn("bot: Great, thank you so much!", transcript)

            meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["number"], "+919876543210")
            self.assertEqual(meta["session_id"], "local-thread-demo")
            self.assertEqual(meta["voice"], "Rami")
            self.assertIn("pet-friendly", meta["task"])
            self.assertEqual(meta["end_reason"], "go_away")
            self.assertEqual(meta["turn_count"], 1)
            self.assertEqual(meta["audio"]["file"], "call.wav")
            self.assertEqual(meta["audio"]["rate"], 24000)
            self.assertGreater(meta["audio"]["duration_s"], 0.0)

    def test_calllog_permission_fallback_and_cli_calls_sync(self):
        import errno
        import io
        import json
        from contextlib import redirect_stdout
        from unittest.mock import patch
        from pickup.cli import main

        with tempfile.TemporaryDirectory() as tmp:
            local_dir = Path(tmp) / "local-calls"
            nas_dir = Path(tmp) / "nas-calls"
            cfg_path = Path(tmp) / "config.toml"
            cfg_path.write_text(
                f'[calllog]\ndir = "{nas_dir}"\nlocal_dir = "{local_dir}"\n'
            )
            cfg = load_config(cfg_path)
            cfg.stt.backend = "scripted"
            cfg.llm.backend = "echo"
            cfg.tts.backend = "silent"
            cfg.call.idle_hangup_s = 1.0
            cfg.call.listen_timeout_s = 1.5
            cfg.vad.silence_s = 0.5

            # Force NAS write failure (EPERM) -> should fall back to local_dir
            def fail_probe(_target):
                return False, "Operation not permitted — grant Pickup network-volume access"

            caller = np.concatenate([silence(0.2), tone(0.8), silence(1.5)])
            audio = FileIO(caller, in_rate=SR, out_rate=24000)
            with patch("pickup.calllog._probe_writable_dir", side_effect=fail_probe):
                sess = CallSession(
                    cfg,
                    audio=audio,
                    stt=ScriptedStt(["hello"]),
                    llm=EchoLlm(),
                    tts=SilentTts(24000),
                    dialer=MockDialer(),
                )
                res = sess.run(number="+911234567890", greeting="Hi.")

            folder = Path(res.log_dir)
            self.assertEqual(folder.parent, local_dir)
            call_log_txt = (folder / "call.log").read_text(encoding="utf-8")
            self.assertIn("Operation not permitted", call_log_txt)
            meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["storage"], "local")
            self.assertEqual(meta["ended_by"], "timeout")
            self.assertEqual(meta["end_reason"], "idle")

            # pickup calls --json lists the local folder
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main(["--config", str(cfg_path), "calls", "--json"])
            self.assertEqual(rc, 0)
            listed = json.loads(buf.getvalue())["calls"]
            self.assertEqual(len(listed), 1)
            self.assertEqual(listed[0]["number"], "+911234567890")
            self.assertEqual(listed[0]["ended_by"], "timeout")

            # pickup sync-calls copies local folder into nas_dir
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main(["--config", str(cfg_path), "sync-calls", "--json"])
            self.assertEqual(rc, 0)
            sync_res = json.loads(buf.getvalue())
            self.assertTrue(sync_res["ok"])
            self.assertEqual(sync_res["copied"], [folder.name])
            self.assertTrue((nas_dir / folder.name / "meta.json").is_file())


class TestEndCallAndRemoteHangup(unittest.TestCase):
    def test_tool_declarations_and_system_instruction_both_protocols(self):
        from pickup.live import _bidi_setup_payload, _interactions_create_payload

        cfg = Config()
        bidi = _bidi_setup_payload(cfg, "models/gemini-live-1")
        bidi_names = [d["name"] for d in bidi["setup"]["tools"][0]["functionDeclarations"]]
        self.assertEqual(bidi_names, ["ask_toby", "end_call"])
        bidi_sys = bidi["setup"]["systemInstruction"]["parts"][0]["text"]
        self.assertIn("end_call", bidi_sys)

        duplex = _interactions_create_payload(cfg, "gemini-live-duplex-1")
        duplex_names = [t["name"] for t in duplex["tools"]]
        self.assertEqual(duplex_names, ["ask_toby", "end_call"])
        self.assertIn("end_call", duplex["system_instruction"])

        # Even if ask_toby is disabled, end_call remains declared
        cfg.live.enable_toby_tool = False
        bidi2 = _bidi_setup_payload(cfg, "models/gemini-live-1")
        self.assertEqual(
            [d["name"] for d in bidi2["setup"]["tools"][0]["functionDeclarations"]],
            ["end_call"],
        )
        duplex2 = _interactions_create_payload(cfg, "gemini-live-duplex-1")
        self.assertEqual([t["name"] for t in duplex2["tools"]], ["end_call"])

    def test_bidi_end_call_drains_audio_hangs_up_and_logs(self):
        import base64
        import json
        from pickup.live import LIVE_OUT_RATE

        pcm_out = (np.ones(480, dtype=np.float32) * 0.1 * 32767.0).astype("<i2").tobytes()
        pcm_b64 = base64.b64encode(pcm_out).decode("ascii")

        fake_ws = _FakeWs([
            {"setupComplete": {}},
            {
                "serverContent": {
                    "outputTranscription": {"text": "Thanks, goodbye!"},
                    "modelTurn": {
                        "parts": [{"inlineData": {"mimeType": "audio/pcm;rate=24000", "data": pcm_b64}}]
                    },
                    "turnComplete": True,
                }
            },
            {
                "toolCall": {
                    "functionCalls": [
                        {"id": "end_1", "name": "end_call", "args": {"reason": "got restaurant info"}}
                    ]
                }
            },
        ])

        with tempfile.TemporaryDirectory() as tmp:
            cfg = Config()
            cfg.llm.backend = "gemini_live_1"
            cfg.call.max_seconds = 10.0
            cfg.call.idle_hangup_s = 10.0
            cfg.calllog.dir = tmp

            audio = FileIO(tone(0.3), in_rate=SR, out_rate=LIVE_OUT_RATE)
            dialer = MockDialer()
            prev = os.environ.get("GEMINI_API_KEY")
            os.environ["GEMINI_API_KEY"] = "test-key"
            try:
                sess = CallSession(
                    cfg,
                    audio=audio,
                    dialer=dialer,
                    live_ws_factory=lambda proto, key: fake_ws,
                    phone_state_fn=lambda: ("active", "00:05"),
                )
                res = sess.run(number="+919876543210", greeting="")
            finally:
                if prev is None:
                    os.environ.pop("GEMINI_API_KEY", None)
                else:
                    os.environ["GEMINI_API_KEY"] = prev

            self.assertEqual(res.end_reason, "agent_hangup")
            self.assertEqual(res.ended_by, "agent")
            self.assertEqual(dialer.hangups, 1)
            self.assertTrue(fake_ws.closed)
            self.assertGreater(len(audio.spoken), 0)
            # Tool response ack sent for end_call
            tool_resps = [m for m in fake_ws.sent if "toolResponse" in m]
            self.assertTrue(any(
                fr.get("name") == "end_call" and fr.get("id") == "end_1"
                for m in tool_resps
                for fr in m["toolResponse"]["functionResponses"]
            ))
            folder = Path(res.log_dir)
            transcript = (folder / "transcript.txt").read_text(encoding="utf-8")
            self.assertIn("[agent ended call: got restaurant info]", transcript)
            meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["end_reason"], "agent_hangup")
            self.assertEqual(meta["ended_by"], "agent")
            self.assertEqual(meta["end_detail"], "got restaurant info")

    def test_duplex_ask_toby_and_duplicate_end_call(self):
        import base64
        import json
        from pickup.live import LIVE_OUT_RATE

        pcm_out = (np.ones(480, dtype=np.float32) * 0.1 * 32767.0).astype("<i2").tobytes()
        pcm_b64 = base64.b64encode(pcm_out).decode("ascii")

        fake_ws = _FakeWs([
            {"event_type": "interaction.created", "interaction_id": "v1_dup"},
            {
                "event_type": "function_call",
                "call_id": "fc_toby",
                "name": "ask_toby",
                "arguments": {"question": "Can we book 8 PM?"},
            },
            {"event_type": "output.audio.append", "stream_id": "out_0", "data": pcm_b64},
            {
                "event_type": "function_call",
                "call_id": "fc_end_1",
                "name": "end_call",
                "arguments": {"reason": "booking confirmed"},
            },
            {
                "event_type": "function_call",
                "call_id": "fc_end_2",
                "name": "end_call",
                "arguments": {"reason": "duplicate"},
            },
        ])

        toby_seen: list[str] = []
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Config()
            cfg.tts.backend = "gemini_live_duplex_1"
            cfg.call.max_seconds = 10.0
            cfg.call.idle_hangup_s = 10.0
            cfg.calllog.dir = tmp

            audio = FileIO(tone(0.3), in_rate=SR, out_rate=LIVE_OUT_RATE)
            dialer = MockDialer()
            prev = os.environ.get("GEMINI_API_KEY")
            os.environ["GEMINI_API_KEY"] = "test-key"
            try:
                sess = CallSession(
                    cfg,
                    audio=audio,
                    dialer=dialer,
                    live_ws_factory=lambda proto, key: fake_ws,
                    live_toby_fn=lambda q: (toby_seen.append(q) or "Yes, 8 PM is good."),
                    phone_state_fn=lambda: ("active", "00:10"),
                )
                res = sess.run(number="+919876543210", greeting="")
            finally:
                if prev is None:
                    os.environ.pop("GEMINI_API_KEY", None)
                else:
                    os.environ["GEMINI_API_KEY"] = prev

            self.assertEqual(toby_seen, ["Can we book 8 PM?"])
            self.assertEqual(res.end_reason, "agent_hangup")
            self.assertEqual(res.ended_by, "agent")
            self.assertEqual(dialer.hangups, 1)
            fn_results = [m for m in fake_ws.sent if m.get("event_type") == "function_result"]
            self.assertTrue(any(m.get("name") == "ask_toby" for m in fn_results))
            self.assertTrue(any(m.get("name") == "end_call" and m.get("call_id") == "fc_end_1" for m in fn_results))
            folder = Path(res.log_dir)
            transcript = (folder / "transcript.txt").read_text(encoding="utf-8")
            self.assertEqual(transcript.count("[agent ended call:"), 1)
            self.assertIn("[agent ended call: booking confirmed]", transcript)
            meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["ended_by"], "agent")
            self.assertEqual(meta["end_reason"], "agent_hangup")

    def test_remote_hangup_closes_promptly_and_logs_caller_ended(self):
        import asyncio
        import json
        import time as _time
        from pickup.live import LIVE_OUT_RATE

        class _SilentHoldWs:
            def __init__(self):
                self.sent = []
                self.closed = False
                self._setup_sent = False

            async def send_json(self, obj):
                self.sent.append(obj)

            async def receive_json(self):
                if not self._setup_sent:
                    self._setup_sent = True
                    return {"setupComplete": {}}
                await asyncio.sleep(0.2)
                return {}

            async def close(self):
                self.closed = True

        # Active for 2 polls, then Phone app goes away ("no-phone-app")
        states = iter([("active", "00:01"), ("active", "00:02"), ("no-phone-app", "")])
        fake_ws = _SilentHoldWs()

        with tempfile.TemporaryDirectory() as tmp:
            cfg = Config()
            cfg.llm.backend = "gemini_live_1"
            cfg.call.max_seconds = 10.0
            cfg.call.idle_hangup_s = 10.0
            cfg.live.phone_poll_s = 0.05
            cfg.calllog.dir = tmp

            audio = FileIO(tone(1.0), in_rate=SR, out_rate=LIVE_OUT_RATE)
            dialer = MockDialer()
            prev = os.environ.get("GEMINI_API_KEY")
            os.environ["GEMINI_API_KEY"] = "test-key"
            t0 = _time.monotonic()
            try:
                with self.assertLogs("pickup", level="INFO"):
                    sess = CallSession(
                        cfg,
                        audio=audio,
                        dialer=dialer,
                        live_ws_factory=lambda proto, key: fake_ws,
                        phone_state_fn=lambda: next(states, ("no-phone-app", "")),
                    )
                    res = sess.run(number="+919876543210", greeting="")
            finally:
                if prev is None:
                    os.environ.pop("GEMINI_API_KEY", None)
                else:
                    os.environ["GEMINI_API_KEY"] = prev
            elapsed = _time.monotonic() - t0

            self.assertLess(elapsed, 2.0)
            self.assertEqual(res.end_reason, "remote_hangup")
            self.assertEqual(res.ended_by, "caller")
            self.assertTrue(fake_ws.closed)
            self.assertEqual(dialer.hangups, 1)
            folder = Path(res.log_dir)
            transcript = (folder / "transcript.txt").read_text(encoding="utf-8")
            self.assertIn("[caller ended the call]", transcript)
            call_log = (folder / "call.log").read_text(encoding="utf-8")
            self.assertIn("since_last_active=", call_log)
            meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["end_reason"], "remote_hangup")
            self.assertEqual(meta["ended_by"], "caller")
            self.assertIn("remote_hangup_detect_s", meta)

    def test_bidi_end_call_waits_for_streaming_audio_turn_complete_and_tail(self):
        import asyncio
        import base64
        import time as _time
        from unittest.mock import patch
        from pickup.live import LIVE_OUT_RATE

        # 0.05 s chunk at 24 kHz = 1200 samples
        chunk_samples = 1200
        chunk_dur_s = chunk_samples / float(LIVE_OUT_RATE)
        pcm_out = (np.ones(chunk_samples, dtype=np.float32) * 0.1 * 32767.0).astype("<i2").tobytes()
        pcm_b64 = base64.b64encode(pcm_out).decode("ascii")

        class _TimedHoldWs:
            def __init__(self, events: list[tuple[float, dict]]):
                self.sent: list[dict] = []
                self._events = list(events)
                self.closed = False

            async def send_json(self, obj: dict) -> None:
                self.sent.append(obj)

            async def receive_json(self) -> dict | None:
                if self._events:
                    delay, item = self._events.pop(0)
                    if delay > 0:
                        await asyncio.sleep(delay)
                    return item
                # Stay open until closed so quiescence (not WS EOF) must end the call.
                while not self.closed:
                    await asyncio.sleep(0.05)
                return None

            async def close(self) -> None:
                self.closed = True

        class _TimestampedFileIO(FileIO):
            def __init__(self, *a, **kw):
                super().__init__(*a, **kw)
                self.write_times: list[float] = []

            def write(self, samples: np.ndarray) -> None:
                super().write(samples)
                self.write_times.append(_time.monotonic())

        fake_ws = _TimedHoldWs([
            (0.0, {"setupComplete": {}}),
            (0.01, {
                "serverContent": {
                    "outputTranscription": {"text": "बहुत-बहुत "},
                    "modelTurn": {
                        "parts": [{"inlineData": {"mimeType": "audio/pcm;rate=24000", "data": pcm_b64}}]
                    },
                }
            }),
            (0.02, {
                "toolCall": {
                    "functionCalls": [
                        {"id": "end_early", "name": "end_call", "args": {"reason": "goodbye"}}
                    ]
                }
            }),
            (0.06, {
                "serverContent": {
                    "outputTranscription": {"text": "धन्यवाद! "},
                    "modelTurn": {
                        "parts": [{"inlineData": {"mimeType": "audio/pcm;rate=24000", "data": pcm_b64}}]
                    },
                }
            }),
            (0.06, {
                "serverContent": {
                    "outputTranscription": {"text": "फिर मिलेंगे।"},
                    "modelTurn": {
                        "parts": [{"inlineData": {"mimeType": "audio/pcm;rate=24000", "data": pcm_b64}}]
                    },
                }
            }),
            (0.06, {
                "serverContent": {
                    "modelTurn": {
                        "parts": [{"inlineData": {"mimeType": "audio/pcm;rate=24000", "data": pcm_b64}}]
                    },
                    "turnComplete": True,
                }
            }),
        ])

        with tempfile.TemporaryDirectory() as tmp:
            cfg = Config()
            cfg.llm.backend = "gemini_live_1"
            cfg.call.max_seconds = 10.0
            cfg.call.idle_hangup_s = 10.0
            cfg.calllog.dir = tmp

            audio = _TimestampedFileIO(tone(0.3), in_rate=SR, out_rate=LIVE_OUT_RATE)
            dialer = MockDialer()
            prev = os.environ.get("GEMINI_API_KEY")
            os.environ["GEMINI_API_KEY"] = "test-key"
            try:
                with (
                    patch("pickup.live.END_CALL_MAX_WAIT_S", 5.0),
                    patch("pickup.live.END_CALL_QUIET_FALLBACK_S", 0.5),
                    patch("pickup.live.END_CALL_TAIL_MARGIN_S", 0.12),
                    patch("pickup.live.END_CALL_MIN_EMPTY_S", 0.18),
                    patch("pickup.live.END_CALL_POLL_S", 0.01),
                ):
                    sess = CallSession(
                        cfg,
                        audio=audio,
                        dialer=dialer,
                        live_ws_factory=lambda proto, key: fake_ws,
                        phone_state_fn=lambda: ("active", "00:05"),
                    )
                    res = sess.run(number="+919876543210", greeting="")
                    ended_at = _time.monotonic()
            finally:
                if prev is None:
                    os.environ.pop("GEMINI_API_KEY", None)
                else:
                    os.environ["GEMINI_API_KEY"] = prev

            self.assertEqual(res.end_reason, "agent_hangup")
            self.assertEqual(res.ended_by, "agent")
            self.assertEqual(dialer.hangups, 1)
            # All 4 chunks (1 before end_call + 3 streamed after) must have been written.
            self.assertEqual(len(audio.written), 4)
            self.assertEqual(len(audio.write_times), 4)
            # Session must have waited at least max(chunk_dur + tail_margin, min_empty) after last write.
            expected_tail = max(chunk_dur_s + 0.12, 0.18)
            self.assertGreaterEqual(ended_at - audio.write_times[-1], expected_tail - 0.02)

            # Transcript should have the full goodbye BEFORE [agent ended call: goodbye]
            transcript = (Path(res.log_dir) / "transcript.txt").read_text(encoding="utf-8")
            bot_idx = transcript.find("बहुत-बहुत धन्यवाद! फिर मिलेंगे।")
            end_idx = transcript.find("[agent ended call: goodbye]")
            self.assertGreaterEqual(bot_idx, 0)
            self.assertGreater(end_idx, bot_idx)

    def test_duplex_end_call_quiet_fallback_and_duplicate_ignored(self):
        import asyncio
        import base64
        import time as _time
        from unittest.mock import patch
        from pickup.live import LIVE_OUT_RATE

        pcm_out = (np.ones(960, dtype=np.float32) * 0.1 * 32767.0).astype("<i2").tobytes()
        pcm_b64 = base64.b64encode(pcm_out).decode("ascii")

        class _TimedHoldWs:
            def __init__(self, events: list[tuple[float, dict]]):
                self.sent: list[dict] = []
                self._events = list(events)
                self.closed = False

            async def send_json(self, obj: dict) -> None:
                self.sent.append(obj)

            async def receive_json(self) -> dict | None:
                if self._events:
                    delay, item = self._events.pop(0)
                    if delay > 0:
                        await asyncio.sleep(delay)
                    return item
                while not self.closed:
                    await asyncio.sleep(0.05)
                return None

            async def close(self) -> None:
                self.closed = True

        class _TimestampedFileIO(FileIO):
            def __init__(self, *a, **kw):
                super().__init__(*a, **kw)
                self.write_times: list[float] = []

            def write(self, samples: np.ndarray) -> None:
                super().write(samples)
                self.write_times.append(_time.monotonic())

        # No turn_complete event arrives -> must fall back to END_CALL_QUIET_FALLBACK_S.
        fake_ws = _TimedHoldWs([
            (0.0, {"event_type": "interaction.created", "interaction_id": "v1_q"}),
            (0.01, {
                "event_type": "function_call",
                "call_id": "fc_end_1",
                "name": "end_call",
                "arguments": {"reason": "done"},
            }),
            (0.04, {"event_type": "output.audio.append", "stream_id": "out_0", "data": pcm_b64}),
            (0.04, {
                "event_type": "function_call",
                "call_id": "fc_end_2",
                "name": "end_call",
                "arguments": {"reason": "duplicate"},
            }),
            (0.05, {"event_type": "output.audio.append", "stream_id": "out_0", "data": pcm_b64}),
            (0.05, {"event_type": "output.audio.append", "stream_id": "out_0", "data": pcm_b64}),
        ])

        with tempfile.TemporaryDirectory() as tmp:
            cfg = Config()
            cfg.tts.backend = "gemini_live_duplex_1"
            cfg.call.max_seconds = 10.0
            cfg.call.idle_hangup_s = 10.0
            cfg.calllog.dir = tmp

            audio = _TimestampedFileIO(tone(0.3), in_rate=SR, out_rate=LIVE_OUT_RATE)
            dialer = MockDialer()
            prev = os.environ.get("GEMINI_API_KEY")
            os.environ["GEMINI_API_KEY"] = "test-key"
            try:
                with (
                    patch("pickup.live.END_CALL_MAX_WAIT_S", 5.0),
                    patch("pickup.live.END_CALL_QUIET_FALLBACK_S", 0.20),
                    patch("pickup.live.END_CALL_TAIL_MARGIN_S", 0.08),
                    patch("pickup.live.END_CALL_MIN_EMPTY_S", 0.12),
                    patch("pickup.live.END_CALL_POLL_S", 0.01),
                ):
                    sess = CallSession(
                        cfg,
                        audio=audio,
                        dialer=dialer,
                        live_ws_factory=lambda proto, key: fake_ws,
                        phone_state_fn=lambda: ("active", "00:05"),
                    )
                    res = sess.run(number="+919876543210", greeting="")
                    ended_at = _time.monotonic()
            finally:
                if prev is None:
                    os.environ.pop("GEMINI_API_KEY", None)
                else:
                    os.environ["GEMINI_API_KEY"] = prev

            self.assertEqual(res.end_reason, "agent_hangup")
            self.assertEqual(res.ended_by, "agent")
            self.assertEqual(len(audio.written), 3)
            self.assertGreaterEqual(ended_at - audio.write_times[-1], 0.18)

            # Duplicate end_call ignored: already_ending ack sent, only 1 transcript entry.
            fn_results = [m for m in fake_ws.sent if m.get("event_type") == "function_result"]
            self.assertTrue(any(
                m.get("call_id") == "fc_end_2" and m.get("result", {}).get("status") == "already_ending"
                for m in fn_results
            ))
            transcript = (Path(res.log_dir) / "transcript.txt").read_text(encoding="utf-8")
            self.assertEqual(transcript.count("[agent ended call:"), 1)
            self.assertIn("[agent ended call: done]", transcript)

    def test_end_call_cap_stops_stuck_stream(self):
        import asyncio
        import base64
        import time as _time
        from unittest.mock import patch
        from pickup.live import LIVE_OUT_RATE

        pcm_out = (np.ones(480, dtype=np.float32) * 0.1 * 32767.0).astype("<i2").tobytes()
        pcm_b64 = base64.b64encode(pcm_out).decode("ascii")

        class _InfiniteAudioWs:
            def __init__(self):
                self.sent: list[dict] = []
                self.closed = False
                self._step = 0

            async def send_json(self, obj: dict) -> None:
                self.sent.append(obj)

            async def receive_json(self) -> dict | None:
                if self.closed:
                    return None
                self._step += 1
                if self._step == 1:
                    return {"setupComplete": {}}
                if self._step == 2:
                    await asyncio.sleep(0.01)
                    return {
                        "toolCall": {
                            "functionCalls": [
                                {"id": "end_cap", "name": "end_call", "args": {"reason": "stuck stream"}}
                            ]
                        }
                    }
                await asyncio.sleep(0.04)
                return {
                    "serverContent": {
                        "modelTurn": {
                            "parts": [{"inlineData": {"mimeType": "audio/pcm;rate=24000", "data": pcm_b64}}]
                        }
                    }
                }

            async def close(self) -> None:
                self.closed = True

        fake_ws = _InfiniteAudioWs()
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Config()
            cfg.llm.backend = "gemini_live_1"
            cfg.call.max_seconds = 10.0
            cfg.call.idle_hangup_s = 10.0
            cfg.calllog.dir = tmp

            audio = FileIO(tone(0.3), in_rate=SR, out_rate=LIVE_OUT_RATE)
            dialer = MockDialer()
            prev = os.environ.get("GEMINI_API_KEY")
            os.environ["GEMINI_API_KEY"] = "test-key"
            t0 = _time.monotonic()
            try:
                with (
                    patch("pickup.live.END_CALL_MAX_WAIT_S", 0.35),
                    patch("pickup.live.END_CALL_QUIET_FALLBACK_S", 0.5),
                    patch("pickup.live.END_CALL_TAIL_MARGIN_S", 0.1),
                    patch("pickup.live.END_CALL_MIN_EMPTY_S", 0.15),
                    patch("pickup.live.END_CALL_POLL_S", 0.01),
                    self.assertLogs("pickup.live", level="WARNING") as cm,
                ):
                    sess = CallSession(
                        cfg,
                        audio=audio,
                        dialer=dialer,
                        live_ws_factory=lambda proto, key: fake_ws,
                        phone_state_fn=lambda: ("active", "00:05"),
                    )
                    res = sess.run(number="+919876543210", greeting="")
            finally:
                if prev is None:
                    os.environ.pop("GEMINI_API_KEY", None)
                else:
                    os.environ["GEMINI_API_KEY"] = prev
            elapsed = _time.monotonic() - t0

            self.assertEqual(res.end_reason, "agent_hangup")
            self.assertEqual(res.ended_by, "agent")
            self.assertEqual(dialer.hangups, 1)
            self.assertGreaterEqual(len(audio.written), 3)
            self.assertGreaterEqual(elapsed, 0.30)
            self.assertLess(elapsed, 2.0)
            self.assertTrue(any("end_call drain cap reached" in m for m in cm.output))


class TestSingleCallWavTimeline(unittest.TestCase):
    def test_single_call_wav_preserves_gaps_and_both_sides(self):
        import json
        from unittest.mock import patch
        from pickup.calllog import CALL_WAV_RATE, CallLogger

        with tempfile.TemporaryDirectory() as tmp:
            cfg = Config()
            cfg.calllog.dir = tmp

            clock = [100.0]

            def fake_monotonic() -> float:
                return clock[0]

            caller_seg = tone(0.1, freq=440.0, amp=0.3)  # 16 kHz, 0.1 s
            t_bot = np.arange(int(0.1 * CALL_WAV_RATE), dtype=np.float32) / CALL_WAV_RATE
            bot_seg = (0.3 * np.sin(2 * np.pi * 880.0 * t_bot)).astype(np.float32)

            with patch("pickup.calllog.time.monotonic", side_effect=fake_monotonic):
                logger = CallLogger(cfg, number="+919876543210", mode="live")
                logger.start()
                # Caller speaks at t = 0.0 s
                logger.add_caller_audio(caller_seg, 16000)
                # 0.4 s gap on the call timeline, then bot speaks at t = 0.4 s
                clock[0] = 100.4
                logger.add_bot_audio(bot_seg, CALL_WAV_RATE)
                folder = logger.finish(turns=[], end_reason="agent_hangup", duration_s=0.6)

            self.assertIsNotNone(folder)
            self.assertTrue((folder / "call.wav").is_file())
            self.assertFalse((folder / "caller.wav").exists())
            self.assertFalse((folder / "bot.wav").exists())

            mix, rate = read_wav(folder / "call.wav")
            self.assertEqual(rate, CALL_WAV_RATE)
            self.assertAlmostEqual(len(mix) / float(rate), 0.6, places=2)

            # Caller region [0.00s .. 0.10s]
            caller_rms = rms(mix[0:int(0.10 * rate)])
            # Silence gap [0.12s .. 0.38s]
            gap_rms = rms(mix[int(0.12 * rate):int(0.38 * rate)])
            # Bot region [0.40s .. 0.50s]
            bot_rms = rms(mix[int(0.40 * rate):int(0.50 * rate)])
            # Trailing silence [0.52s .. 0.60s]
            tail_rms = rms(mix[int(0.52 * rate):])

            self.assertGreater(caller_rms, 0.15)
            self.assertLess(gap_rms, 1e-4)
            self.assertGreater(bot_rms, 0.15)
            self.assertLess(tail_rms, 1e-4)

            meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
            self.assertAlmostEqual(meta["caller_audio_s"], 0.1, places=3)
            self.assertAlmostEqual(meta["bot_audio_s"], 0.1, places=3)
            self.assertEqual(meta["audio"], {"file": "call.wav", "rate": 24000, "duration_s": 0.6})

    def test_overlap_clipping_burst_and_edge_cases(self):
        from unittest.mock import patch
        from pickup.calllog import CALL_WAV_RATE, CallLogger

        with tempfile.TemporaryDirectory() as tmp:
            cfg = Config()
            cfg.calllog.dir = tmp

            # 1) Overlapping loud caller + bot should sum and clip cleanly to [-1, 1]
            clock = [50.0]
            with patch("pickup.calllog.time.monotonic", side_effect=lambda: clock[0]):
                logger = CallLogger(cfg, number="111", mode="live")
                logger.start()
                # Zero-length chunks are ignored safely
                logger.add_caller_audio(np.zeros(0, dtype=np.float32), 16000)
                logger.add_bot_audio(np.zeros(0, dtype=np.float32), 24000)
                # Overlapping speakers at t=0.0
                logger.add_caller_audio(np.full(1600, 0.8, dtype=np.float32), 16000)  # 0.1s
                logger.add_bot_audio(np.full(2400, 0.8, dtype=np.float32), 24000)     # 0.1s
                # Single huge chunk exceeding duration_s
                clock[0] = 50.2
                logger.add_bot_audio(np.full(24000, 0.25, dtype=np.float32), 24000)   # 1.0s -> ends at 1.2s
                folder = logger.finish(turns=[], end_reason="idle", duration_s=0.5)

            mix, rate = read_wav(folder / "call.wav")
            self.assertEqual(rate, CALL_WAV_RATE)
            self.assertAlmostEqual(len(mix) / float(rate), 1.2, places=2)
            # First 0.1s was 0.8 + 0.8 = 1.6 -> clipped to ~1.0
            self.assertGreater(float(np.mean(mix[100:2300])), 0.99)
            self.assertLessEqual(float(np.max(np.abs(mix))), 1.0)
            # Gap [0.11s .. 0.19s] is silence
            self.assertLess(rms(mix[int(0.11 * rate):int(0.19 * rate)]), 1e-4)

            # 2) Empty call (no audio, duration 0) writes valid empty call.wav
            logger2 = CallLogger(cfg, number="222", mode="live")
            logger2.start()
            folder2 = logger2.finish(turns=[], end_reason="idle", duration_s=0.0)
            mix2, rate2 = read_wav(folder2 / "call.wav")
            self.assertEqual(rate2, CALL_WAV_RATE)
            self.assertEqual(len(mix2), 0)


class TestDuplexBargeIn(unittest.TestCase):
    @staticmethod
    def _pcm_b64(amp: float, samples: int = 2400) -> str:
        import base64

        pcm = (np.full(samples, amp, dtype=np.float32) * 32767.0).astype("<i2").tobytes()
        return base64.b64encode(pcm).decode("ascii")

    def test_duplex_barge_in_clears_playback_suppresses_reply_and_resumes_next_turn(self):
        import asyncio
        import threading
        import time as _time
        from pickup.audio import AudioIO
        from pickup.live import GeminiLiveSession, LIVE_IN_RATE, LIVE_OUT_RATE

        class _PacedBargeInAudio(AudioIO):
            def __init__(self):
                self.in_rate = LIVE_IN_RATE
                self.out_rate = LIVE_OUT_RATE
                self.spoken: list[np.ndarray] = []
                self.caller_speak = threading.Event()
                self.barge_chunks_fed = 0
                self.barge_done = threading.Event()
                self._closed = False

            def start(self) -> None:
                pass

            def read(self, frames: int) -> np.ndarray:
                _time.sleep(0.015)
                if self.caller_speak.is_set() and self.barge_chunks_fed < 6:
                    self.barge_chunks_fed += 1
                    if self.barge_chunks_fed >= 6:
                        self.barge_done.set()
                    return np.full(frames, 0.25, dtype=np.float32)
                return np.zeros(frames, dtype=np.float32)

            def write(self, samples: np.ndarray) -> None:
                self.spoken.append(samples.copy())
                # Simulate real playback duration so queued chunks stay pending
                _time.sleep(0.04)

            def close(self) -> None:
                self._closed = True

        audio = _PacedBargeInAudio()
        reply1_initial_b64 = self._pcm_b64(0.15)
        reply1_late_b64 = self._pcm_b64(0.25)
        reply2_b64 = self._pcm_b64(0.45)

        class _DuplexBargeInWs:
            def __init__(self):
                self.sent: list[dict] = []
                self.closed = False
                self._step = 0

            async def send_json(self, obj: dict) -> None:
                self.sent.append(obj)

            async def receive_json(self) -> dict | None:
                self._step += 1
                if self._step == 1:
                    return {"event_type": "interaction.created", "interaction_id": "dup_barge"}
                if self._step == 2:
                    return {"event_type": "output.audio.start", "stream_id": "out_1"}
                if 3 <= self._step <= 10:
                    # Burst of 8 chunks for reply 1 (~800ms queued ahead of real time)
                    return {"event_type": "output.audio.append", "stream_id": "out_1", "data": reply1_initial_b64}
                if self._step == 11:
                    # Caller starts talking mid-reply
                    audio.caller_speak.set()
                    while not audio.barge_done.is_set():
                        await asyncio.sleep(0.01)
                    await asyncio.sleep(0.05)
                    # Late chunks from interrupted reply 1 must be suppressed
                    return {"event_type": "output.audio.append", "stream_id": "out_1", "data": reply1_late_b64}
                if self._step == 12:
                    return {"event_type": "output.audio.append", "stream_id": "out_1", "data": reply1_late_b64}
                if self._step == 13:
                    # Caller turn completes -> boundary unsuppresses next reply
                    return {"event_type": "output.transcript.start", "transcript_id": "u1", "source": "user"}
                if self._step == 14:
                    return {"event_type": "output.transcript.delta", "transcript_id": "u1", "text": "Wait, hold on"}
                if self._step == 15:
                    return {"event_type": "output.transcript.stop", "transcript_id": "u1"}
                if self._step == 16:
                    return {"event_type": "output.audio.start", "stream_id": "out_2"}
                if self._step == 17:
                    return {"event_type": "output.audio.append", "stream_id": "out_2", "data": reply2_b64}
                if self._step == 18:
                    return {"event_type": "output.transcript.start", "transcript_id": "m2", "source": "model"}
                if self._step == 19:
                    return {"event_type": "output.transcript.delta", "transcript_id": "m2", "text": "Sure, go ahead."}
                if self._step == 20:
                    return {"event_type": "output.transcript.stop", "transcript_id": "m2"}
                if self._step == 21:
                    await asyncio.sleep(0.1)
                    return {"event_type": "interaction.completed"}
                return None

            async def close(self) -> None:
                self.closed = True

        fake_ws = _DuplexBargeInWs()
        cfg = Config()
        cfg.tts.backend = "gemini_live_duplex_1"
        cfg.call.max_seconds = 10.0
        cfg.call.idle_hangup_s = 10.0
        cfg.vad.energy = 0.004
        cfg.live.duplex_barge_in = True
        cfg.live.duplex_barge_in_min_s = 0.18

        prev = os.environ.get("GEMINI_API_KEY")
        os.environ["GEMINI_API_KEY"] = "test-key"
        try:
            sess = GeminiLiveSession(
                cfg,
                "gemini_live_duplex_1",
                audio,
                ws_factory=lambda proto, key: fake_ws,
            )
            res = sess.run(greeting="Hi there.")
        finally:
            if prev is None:
                os.environ.pop("GEMINI_API_KEY", None)
            else:
                os.environ["GEMINI_API_KEY"] = prev

        self.assertTrue(res.setup_ok)
        # Classify played chunks by amplitude: 0.15 (reply 1 initial), 0.25 (reply 1 late), 0.45 (reply 2)
        means = [float(np.mean(c)) for c in audio.spoken]
        reply1_initial_played = [m for m in means if 0.10 <= m <= 0.20]
        reply1_late_played = [m for m in means if 0.21 <= m <= 0.32]
        reply2_played = [m for m in means if 0.40 <= m <= 0.50]

        # Playback cleared mid-reply: fewer than all 8 initial chunks played
        self.assertGreater(len(reply1_initial_played), 0)
        self.assertLess(len(reply1_initial_played), 8)
        # Remaining chunks of interrupted reply were suppressed (never enqueued)
        self.assertEqual(len(reply1_late_played), 0)
        # Next reply after caller turn boundary played cleanly
        self.assertEqual(len(reply2_played), 1)
        # No unsupported per-reply cancel event sent; caller audio kept streaming via input.audio.append
        sent_types = [m.get("event_type") for m in fake_ws.sent]
        self.assertIn("input.audio.append", sent_types)
        self.assertNotIn("interaction.cancel", sent_types)
        self.assertNotIn("input.audio.stop", sent_types)

    def test_duplex_quiet_caller_and_short_backchannel_do_not_cut_off_bot(self):
        import asyncio
        import time as _time
        from pickup.audio import AudioIO
        from pickup.live import GeminiLiveSession, LIVE_IN_RATE, LIVE_OUT_RATE

        class _QuietAndClickAudio(AudioIO):
            def __init__(self):
                self.in_rate = LIVE_IN_RATE
                self.out_rate = LIVE_OUT_RATE
                self.spoken: list[np.ndarray] = []
                self._n = 0

            def start(self) -> None:
                pass

            def read(self, frames: int) -> np.ndarray:
                _time.sleep(0.02)
                self._n += 1
                # One short 60ms click/backchannel (< 200ms threshold), otherwise quiet noise below vad.energy
                if self._n == 3:
                    return np.full(frames, 0.2, dtype=np.float32)
                return np.full(frames, 0.001, dtype=np.float32)

            def write(self, samples: np.ndarray) -> None:
                self.spoken.append(samples.copy())
                _time.sleep(0.03)

            def close(self) -> None:
                pass

        audio = _QuietAndClickAudio()
        chunk_b64 = self._pcm_b64(0.15)

        class _SixChunkWs:
            def __init__(self):
                self.sent = []
                self._step = 0

            async def send_json(self, obj: dict) -> None:
                self.sent.append(obj)

            async def receive_json(self) -> dict | None:
                self._step += 1
                if self._step == 1:
                    return {"event_type": "interaction.created", "interaction_id": "dup_quiet"}
                if 2 <= self._step <= 7:
                    return {"event_type": "output.audio.append", "stream_id": "out_1", "data": chunk_b64}
                if self._step == 8:
                    await asyncio.sleep(0.30)
                    return {"event_type": "interaction.completed"}
                return None

            async def close(self) -> None:
                pass

        cfg = Config()
        cfg.tts.backend = "gemini_live_duplex_1"
        cfg.call.max_seconds = 10.0
        cfg.call.idle_hangup_s = 10.0
        cfg.vad.energy = 0.004
        cfg.live.duplex_barge_in = True
        cfg.live.duplex_barge_in_min_s = 0.20

        prev = os.environ.get("GEMINI_API_KEY")
        os.environ["GEMINI_API_KEY"] = "test-key"
        try:
            sess = GeminiLiveSession(
                cfg,
                "gemini_live_duplex_1",
                audio,
                ws_factory=lambda proto, key: _SixChunkWs(),
            )
            sess.run(greeting="Hi.")
        finally:
            if prev is None:
                os.environ.pop("GEMINI_API_KEY", None)
            else:
                os.environ["GEMINI_API_KEY"] = prev

        # All 6 bot chunks played without false barge-in
        self.assertEqual(len(audio.spoken), 6)

    def test_duplex_barge_in_off_when_playback_idle_and_output_interrupted_handled(self):
        import asyncio
        import time as _time
        from pickup.audio import AudioIO
        from pickup.live import GeminiLiveSession, LIVE_IN_RATE, LIVE_OUT_RATE

        class _LoudThenQuietAudio(AudioIO):
            def __init__(self):
                self.in_rate = LIVE_IN_RATE
                self.out_rate = LIVE_OUT_RATE
                self.spoken: list[np.ndarray] = []
                self._n = 0

            def start(self) -> None:
                pass

            def read(self, frames: int) -> np.ndarray:
                _time.sleep(0.015)
                self._n += 1
                # Loud caller speech during initial idle window, then silence
                if self._n <= 8:
                    return np.full(frames, 0.3, dtype=np.float32)
                return np.zeros(frames, dtype=np.float32)

            def write(self, samples: np.ndarray) -> None:
                self.spoken.append(samples.copy())
                _time.sleep(0.03)

            def close(self) -> None:
                pass

        audio = _LoudThenQuietAudio()
        chunk_b64 = self._pcm_b64(0.15)
        after_int_b64 = self._pcm_b64(0.45)

        class _IdleThenInterruptWs:
            def __init__(self):
                self.sent = []
                self._step = 0

            async def send_json(self, obj: dict) -> None:
                self.sent.append(obj)

            async def receive_json(self) -> dict | None:
                self._step += 1
                if self._step == 1:
                    return {"event_type": "interaction.created", "interaction_id": "dup_idle"}
                if self._step == 2:
                    # Wait while caller speaks during idle playback -> must NOT arm suppression
                    await asyncio.sleep(0.20)
                    return {"event_type": "output.audio.append", "stream_id": "out_1", "data": chunk_b64}
                if 3 <= self._step <= 6:
                    return {"event_type": "output.audio.append", "stream_id": "out_1", "data": chunk_b64}
                if self._step == 7:
                    # wait until at least one bot chunk has actually been written before interrupting
                    for _ in range(100):
                        if audio.spoken:
                            break
                        await asyncio.sleep(0.01)
                    # Documented Interactions API server interrupt event clears queued playback
                    return {"event_type": "output.interrupted"}
                if self._step == 8:
                    return {"event_type": "output.audio.append", "stream_id": "out_2", "data": after_int_b64}
                if self._step == 9:
                    await asyncio.sleep(0.10)
                    return {"event_type": "interaction.completed"}
                return None

            async def close(self) -> None:
                pass

        cfg = Config()
        cfg.tts.backend = "gemini_live_duplex_1"
        cfg.call.max_seconds = 10.0
        cfg.call.idle_hangup_s = 10.0

        prev = os.environ.get("GEMINI_API_KEY")
        os.environ["GEMINI_API_KEY"] = "test-key"
        try:
            sess = GeminiLiveSession(
                cfg,
                "gemini_live_duplex_1",
                audio,
                ws_factory=lambda proto, key: _IdleThenInterruptWs(),
            )
            sess.run(greeting="Hi.")
        finally:
            if prev is None:
                os.environ.pop("GEMINI_API_KEY", None)
            else:
                os.environ["GEMINI_API_KEY"] = prev

        means = [float(np.mean(c)) for c in audio.spoken]
        # Bot audio after idle caller speech was NOT suppressed, and output.interrupted cleared the burst
        self.assertGreater(len([m for m in means if 0.10 <= m <= 0.20]), 0)
        self.assertLess(len([m for m in means if 0.10 <= m <= 0.20]), 5)
        self.assertEqual(len([m for m in means if 0.40 <= m <= 0.50]), 1)

    def test_bidi_path_untouched_by_duplex_barge_in(self):
        import asyncio
        import time as _time
        from pickup.audio import AudioIO
        from pickup.live import GeminiLiveSession, LIVE_IN_RATE, LIVE_OUT_RATE

        class _LoudCallerAudio(AudioIO):
            def __init__(self):
                self.in_rate = LIVE_IN_RATE
                self.out_rate = LIVE_OUT_RATE
                self.spoken: list[np.ndarray] = []

            def start(self) -> None:
                pass

            def read(self, frames: int) -> np.ndarray:
                _time.sleep(0.015)
                return np.full(frames, 0.3, dtype=np.float32)

            def write(self, samples: np.ndarray) -> None:
                self.spoken.append(samples.copy())
                _time.sleep(0.025)

            def close(self) -> None:
                pass

        audio = _LoudCallerAudio()
        chunk_b64 = self._pcm_b64(0.15)

        class _BidiWs:
            def __init__(self):
                self.sent = []
                self._step = 0

            async def send_json(self, obj: dict) -> None:
                self.sent.append(obj)

            async def receive_json(self) -> dict | None:
                self._step += 1
                if self._step == 1:
                    return {"setupComplete": {}}
                if 2 <= self._step <= 6:
                    return {
                        "serverContent": {
                            "modelTurn": {
                                "parts": [{"inlineData": {"mimeType": "audio/pcm;rate=24000", "data": chunk_b64}}]
                            }
                        }
                    }
                if self._step == 7:
                    await asyncio.sleep(0.25)
                    return {"goAway": {"timeLeft": "0s"}}
                return None

            async def close(self) -> None:
                pass

        cfg = Config()
        cfg.llm.backend = "gemini_live_1"
        cfg.call.max_seconds = 10.0
        cfg.call.idle_hangup_s = 10.0

        prev = os.environ.get("GEMINI_API_KEY")
        os.environ["GEMINI_API_KEY"] = "test-key"
        try:
            sess = GeminiLiveSession(
                cfg,
                "gemini_live_1",
                audio,
                ws_factory=lambda proto, key: _BidiWs(),
            )
            sess.run(greeting="Hi.")
        finally:
            if prev is None:
                os.environ.pop("GEMINI_API_KEY", None)
            else:
                os.environ["GEMINI_API_KEY"] = prev

        # Bidi relies solely on serverContent.interrupted; all 5 chunks play despite loud caller audio
        self.assertEqual(len(audio.spoken), 5)


if __name__ == "__main__":
    unittest.main()
