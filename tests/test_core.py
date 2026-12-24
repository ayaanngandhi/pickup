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
from pickup.llm import EchoLlm  # noqa: E402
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


if __name__ == "__main__":
    unittest.main()
