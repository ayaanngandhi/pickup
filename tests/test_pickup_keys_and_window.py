"""Tests for pickup-only activation/recording, Gemini key-ring rotation, voice Jori, and CLI keys.

100% offline — all WebSockets, audio devices, and Phone.app states are mocked.
"""
from __future__ import annotations

import asyncio
import contextlib
import io
import json
import os
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

from pickup.audio import FileIO
from pickup.cli import main as cli_main
from pickup.config import Config
from pickup.keys import (
    KeyRing,
    compute_exhausted_until,
    format_reopens_in,
    is_quota_error,
    key_status_json,
    mask_key,
    next_pacific_midnight_ts,
)
from pickup.live import (
    LIVE_OUT_RATE,
    GeminiLiveSession,
    LiveError,
    _bidi_setup_payload,
    _interactions_create_payload,
    build_live_system_instruction,
)
from pickup.llm import BRAIN_SPECS, ChatLlm, brain_availability
from pickup.session import CallSession, build_llm
from pickup.telephony import MockDialer
from pickup.tts import TTS_SPECS, check_tts_backend


class _TrackingFileIO(FileIO):
    def __init__(self, caller: np.ndarray | None, in_rate: int = 16000, out_rate: int = 24000):
        super().__init__(caller, in_rate=in_rate, out_rate=out_rate)
        self.started_count = 0
        self.closed_count = 0

    def start(self) -> None:
        self.started_count += 1
        super().start()

    def close(self) -> None:
        self.closed_count += 1
        super().close()


class _FakeWs:
    def __init__(self, incoming: list[dict | None]):
        self._incoming = list(incoming)
        self.sent: list[dict] = []
        self.closed = False

    async def send_json(self, obj: dict) -> None:
        self.sent.append(obj)

    async def receive_json(self) -> dict | None:
        if self._incoming:
            await asyncio.sleep(0.01)
            return self._incoming.pop(0)
        await asyncio.sleep(0.05)
        return None

    async def close(self) -> None:
        self.closed = True


class TestPickupOnlyActivationAndRecording(unittest.TestCase):
    def test_unanswered_call_skips_live_audio_and_calllog(self):
        """If the call is never answered, do not invoke Gemini Live, audio.start(), or create a log folder."""
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Config()
            cfg.tts.backend = "gemini_live_1"
            cfg.llm.backend = "gemini_live_1"
            cfg.call.answer_timeout_s = 0.15
            cfg.calllog.dir = tmp

            audio = _TrackingFileIO(np.zeros(16000, dtype=np.float32), in_rate=16000, out_rate=LIVE_OUT_RATE)
            dialer = MockDialer()
            ws_called = []

            prev_key = os.environ.get("GEMINI_API_KEY")
            prev_keys = os.environ.get("GEMINI_API_KEYS")
            os.environ["GEMINI_API_KEY"] = "test-key-unanswered-123456"
            os.environ.pop("GEMINI_API_KEYS", None)
            try:
                sess = CallSession(
                    cfg,
                    audio=audio,
                    dialer=dialer,
                    live_ws_factory=lambda proto, key: ws_called.append((proto, key)),
                    phone_state_fn=lambda: ("confirm", "Calling..."),
                    wait_for_answer=True,
                )
                # Speed up polling in test
                orig_wait = sess._wait_for_answer
                sess._wait_for_answer = lambda poll_fn=None, poll_interval=0.02: orig_wait(
                    poll_fn=poll_fn, poll_interval=0.02
                )
                res = sess.run(number="+919876543210", greeting="Hello")
            finally:
                if prev_key is None:
                    os.environ.pop("GEMINI_API_KEY", None)
                else:
                    os.environ["GEMINI_API_KEY"] = prev_key
                if prev_keys is not None:
                    os.environ["GEMINI_API_KEYS"] = prev_keys

            self.assertEqual(res.end_reason, "no_answer")
            self.assertEqual(res.log_dir, "")
            self.assertEqual(dialer.calls, ["+919876543210"])
            self.assertEqual(dialer.hangups, 1)
            self.assertEqual(audio.started_count, 0)
            self.assertEqual(ws_called, [])
            # No empty log folder created
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_live_and_logger_start_only_after_pickup_and_greet_on_pickup(self):
        """Voice model + CallLogger + AudioIO start strictly AFTER pickup; kickoff announces pickup."""
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Config()
            cfg.tts.backend = "gemini_live_1"
            cfg.llm.backend = "gemini_live_1"
            cfg.call.answer_timeout_s = 2.0
            cfg.call.max_seconds = 3.0
            cfg.call.idle_hangup_s = 2.0
            cfg.live.phone_poll_s = 0.05
            cfg.calllog.dir = tmp
            cfg.live.key_state_file = str(Path(tmp) / "key_state.json")

            events: list[str] = []
            # Two ringing polls before pickup ("active" + "00:01"), then active, then hangup
            poll_seq = iter([
                ("confirm", "Dialing"),
                ("confirm", "Ringing"),
                ("active", "00:01"),
                ("active", "00:02"),
                ("idle", ""),
            ])

            def fake_phone_state():
                st = next(poll_seq, ("idle", ""))
                events.append(f"poll:{st[0]}:{st[1]}")
                return st

            fake_ws = _FakeWs([{"setupComplete": {}}, None])

            def fake_ws_factory(proto, key):
                events.append("ws_connect")
                return fake_ws

            audio = _TrackingFileIO(np.zeros(8000, dtype=np.float32), in_rate=16000, out_rate=LIVE_OUT_RATE)
            orig_start = audio.start

            def tracked_start():
                events.append("audio_start")
                orig_start()

            audio.start = tracked_start
            dialer = MockDialer()

            prev_key = os.environ.get("GEMINI_API_KEY")
            prev_keys = os.environ.get("GEMINI_API_KEYS")
            os.environ["GEMINI_API_KEY"] = "test-key-pickup-123456"
            os.environ.pop("GEMINI_API_KEYS", None)
            try:
                sess = CallSession(
                    cfg,
                    audio=audio,
                    dialer=dialer,
                    live_ws_factory=fake_ws_factory,
                    phone_state_fn=fake_phone_state,
                    wait_for_answer=True,
                )
                orig_wait = sess._wait_for_answer
                sess._wait_for_answer = lambda poll_fn=None, poll_interval=0.01: orig_wait(
                    poll_fn=poll_fn, poll_interval=0.01
                )
                res = sess.run(number="+919876543210", task="Ask if they are open.")
            finally:
                if prev_key is None:
                    os.environ.pop("GEMINI_API_KEY", None)
                else:
                    os.environ["GEMINI_API_KEY"] = prev_key
                if prev_keys is not None:
                    os.environ["GEMINI_API_KEYS"] = prev_keys

            # Order verification: pickup poll MUST happen before audio_start and ws_connect
            idx_pickup = events.index("poll:active:00:01")
            idx_audio = events.index("audio_start")
            idx_ws = events.index("ws_connect")
            self.assertLess(idx_pickup, idx_audio)
            self.assertLess(idx_audio, idx_ws)
            self.assertTrue(res.log_dir)
            self.assertTrue((Path(res.log_dir) / "call.wav").is_file())

            # Bidi kickoff message tells the model the call has just been picked up
            kickoffs = [m for m in fake_ws.sent if "clientContent" in m]
            self.assertTrue(kickoffs)
            kickoff_text = kickoffs[0]["clientContent"]["turns"][0]["parts"][0]["text"]
            self.assertIn("The call has just been picked up", kickoff_text)
            self.assertIn("CALL BRIEFING", kickoff_text)

            # Duplex system instruction also tells the model the call has just been picked up
            duplex_sys = build_live_system_instruction(cfg, greeting="Hi!", duplex=True, task="")
            self.assertIn("The call has just been picked up", duplex_sys)


class TestKeyRingAndRotation(unittest.TestCase):
    def test_reset_time_parsing_and_midnight_pacific_default(self):
        # Fixed reference timestamp: 2026-12-26 10:00:00 America/Los_Angeles
        la_tz = ZoneInfo("America/Los_Angeles")
        now_dt = datetime(2026, 12, 26, 10, 0, 0, tzinfo=la_tz)
        now_ts = now_dt.timestamp()

        # 1. Explicit retry hint: "retry in 15h8m16s"
        expected_delta = 15 * 3600 + 8 * 60 + 16
        until_hint = compute_exhausted_until(
            "RESOURCE_EXHAUSTED: quota exceeded, please retry in 15h8m16s", now=now_ts
        )
        self.assertAlmostEqual(until_hint - now_ts, expected_delta, places=2)

        # 2. Per-minute limit -> 60s
        until_rpm = compute_exhausted_until("429 rate limit: requests per minute exceeded", now=now_ts)
        self.assertAlmostEqual(until_rpm - now_ts, 60.0, places=2)

        # 3. Default RPD reset -> next midnight Pacific (14 hours from 10:00 AM LA)
        until_default = compute_exhausted_until("429 RESOURCE_EXHAUSTED: daily quota hit", now=now_ts)
        expected_midnight = datetime(2026, 12, 27, 0, 0, 0, tzinfo=la_tz).timestamp()
        self.assertEqual(until_default, expected_midnight)
        self.assertEqual(until_default, next_pacific_midnight_ts(now_ts))

        # 4. Human formatting (< 60 min vs >= 60 min)
        self.assertEqual(format_reopens_in(45 * 60), "45m")
        self.assertEqual(format_reopens_in(135 * 60), "2h 15m")
        self.assertEqual(format_reopens_in(120 * 60), "2h")
        self.assertTrue(is_quota_error("HTTP 429 Too Many Requests"))
        self.assertTrue(is_quota_error("RESOURCE_EXHAUSTED"))
        self.assertTrue(is_quota_error("rate_limit_exceeded"))
        self.assertFalse(is_quota_error("invalid argument"))

    def test_rotation_on_mocked_429_and_all_exhausted_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_file = Path(tmp) / "key_state.json"
            k1 = "AIzaSyKEYONE1111111111111111111111111111"
            k2 = "AIzaSyKEYTWO2222222222222222222222222222"
            ring = KeyRing(state_path=state_file, env={"GEMINI_API_KEYS": f"{k1},{k2}"})

            cfg = Config()
            cfg.tts.backend = "gemini_live_1"
            cfg.call.max_seconds = 2.0
            cfg.call.idle_hangup_s = 2.0
            cfg.live.key_state_file = str(state_file)

            seen_keys: list[str] = []

            def ws_factory(proto, key):
                seen_keys.append(key)
                if key == k1:
                    raise RuntimeError("HTTP 429 RESOURCE_EXHAUSTED: retry in 45m")
                return _FakeWs([{"setupComplete": {}}, {"goAway": {"reason": "done"}}])

            audio = FileIO(np.zeros(4000, dtype=np.float32), in_rate=16000, out_rate=LIVE_OUT_RATE)
            audio.start()
            sess = GeminiLiveSession(
                cfg,
                "gemini_live_1",
                audio,
                ws_factory=ws_factory,
                key_ring=ring,
            )
            res = sess.run(greeting="Hi")
            audio.close()

            self.assertTrue(res.setup_ok)
            self.assertEqual(seen_keys, [k1, k2])

            # State file persisted k1 as exhausted, never stores raw keys
            raw_state = state_file.read_text(encoding="utf-8")
            self.assertNotIn(k1, raw_state)
            self.assertNotIn(k2, raw_state)
            self.assertIn(mask_key(k1), raw_state)

            # Status shows k1 exhausted (~45m) and k2 ok + active
            st = ring.status("gemini")
            keys_rows = st["providers"][0]["keys"]
            self.assertEqual(keys_rows[0]["status"], "exhausted")
            self.assertEqual(keys_rows[0]["reopens_in"], "45m")
            self.assertEqual(keys_rows[1]["status"], "ok")
            self.assertTrue(keys_rows[1]["active"])

            # Now exhaust k2 as well -> next session raises LiveError naming earliest reopen time
            def ws_factory_all_429(proto, key):
                raise RuntimeError("HTTP 429 RESOURCE_EXHAUSTED: retry in 2h15m")

            audio2 = FileIO(np.zeros(4000, dtype=np.float32), in_rate=16000, out_rate=LIVE_OUT_RATE)
            audio2.start()
            sess2 = GeminiLiveSession(
                cfg,
                "gemini_live_1",
                audio2,
                ws_factory=ws_factory_all_429,
                key_ring=ring,
            )
            with self.assertRaises(LiveError) as ctx:
                sess2.run(greeting="Hi")
            audio2.close()
            self.assertIn("exhausted", str(ctx.exception))
            self.assertIn("45m", str(ctx.exception))

    def test_cli_keys_json_and_pool_availability(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_file = Path(tmp) / "key_state.json"
            k1 = "AIzaSyCLIKEY1111111111111111111111111111"
            k2 = "AIzaSyCLIKEY2222222222222222222222222222"

            prev_env = {
                "GEMINI_API_KEYS": os.environ.get("GEMINI_API_KEYS"),
                "GEMINI_API_KEY": os.environ.get("GEMINI_API_KEY"),
                "PICKUP_KEY_STATE_FILE": os.environ.get("PICKUP_KEY_STATE_FILE"),
            }
            os.environ["GEMINI_API_KEYS"] = f"{k1},{k2}"
            os.environ["GEMINI_API_KEY"] = k1  # duplicate should be deduped
            os.environ["PICKUP_KEY_STATE_FILE"] = str(state_file)
            try:
                ring = KeyRing(state_path=state_file)
                ring.mark_exhausted("gemini", k1, "429 retry in 35m")

                # Availability should still be True because k2 is healthy
                avail_tts, _ = check_tts_backend("gemini_live_1")
                avail_brain, _ = brain_availability(BRAIN_SPECS["gemini_live_1"])
                self.assertTrue(avail_tts)
                self.assertTrue(avail_brain)

                # CLI `pickup keys --json`
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    rc = cli_main(["keys", "--json"])
                self.assertEqual(rc, 0)
                data = json.loads(buf.getvalue())
                gem = next(p for p in data["providers"] if p["id"] == "gemini")
                self.assertEqual(gem["total"], 2)
                self.assertEqual(gem["healthy"], 1)
                self.assertEqual(gem["exhausted"], 1)
                self.assertEqual(gem["keys"][0]["status"], "exhausted")
                self.assertEqual(gem["keys"][0]["reopens_in"], "35m")
                self.assertEqual(gem["keys"][1]["status"], "ok")
                self.assertTrue(gem["keys"][1]["active"])
                # Never leaks raw keys
                self.assertNotIn(k1, buf.getvalue())
                self.assertNotIn(k2, buf.getvalue())

                # key_status_json helper matches
                helper_data = json.loads(key_status_json("gemini", state_path=state_file))
                self.assertEqual(helper_data["providers"][0]["healthy"], 1)

                # Exhaust k2 too -> availability becomes False with reopen time
                ring.mark_exhausted("gemini", k2, "429 retry in 2h")
                avail_tts2, reason_tts2 = check_tts_backend("gemini_live_1")
                avail_brain2, reason_brain2 = brain_availability(BRAIN_SPECS["gemini_live_1"])
                self.assertFalse(avail_tts2)
                self.assertIn("35m", reason_tts2)
                self.assertFalse(avail_brain2)
                self.assertIn("35m", reason_brain2)
            finally:
                for k, v in prev_env.items():
                    if v is None:
                        os.environ.pop(k, None)
                    else:
                        os.environ[k] = v


class TestVoiceJoriAndOpenAiCompat(unittest.TestCase):
    def test_jori_voice_everywhere_and_keyless_openai_compat(self):
        cfg = Config()
        self.assertEqual(cfg.live.voice, "Jori")
        self.assertEqual(cfg.live.duplex_voice, "Jori")
        self.assertEqual(TTS_SPECS["gemini_live_1"].default_voice, "Jori")
        self.assertEqual(TTS_SPECS["gemini_live_duplex_1"].default_voice, "Jori")

        bidi = _bidi_setup_payload(cfg, "models/gemini-live-1")
        self.assertEqual(
            bidi["setup"]["generationConfig"]["speechConfig"]["voiceConfig"]["prebuiltVoiceConfig"]["voiceName"],
            "Jori",
        )
        duplex = _interactions_create_payload(cfg, "gemini-live-duplex-1")
        self.assertEqual(duplex["generation_config"]["speech_config"][0]["voice"], "Jori")

        # Keyless local OpenAI-compatible endpoint (e.g. Ollama)
        cfg.llm.backend = "openai_compat"
        cfg.llm.base_url = "http://127.0.0.1:11434/v1"
        cfg.llm.model = "llama3.2"
        cfg.llm.api_key_env = ""
        llm = build_llm(cfg)
        self.assertIsInstance(llm, ChatLlm)
        self.assertNotIn("Authorization", llm._headers())


if __name__ == "__main__":
    unittest.main()
