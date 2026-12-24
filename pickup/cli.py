"""pickup CLI: doctor | devices | say | call"""
from __future__ import annotations

import argparse
import logging
import sys

from .config import load_config


def _cmd_doctor(args) -> int:
    from .doctor import run_doctor
    return run_doctor(load_config(args.config))


def _cmd_devices(args) -> int:
    from .audio import list_devices
    for d in list_devices():
        print(f"[{d['index']:>2}] in={d['in']} out={d['out']} {d['name']}")
    return 0


def _cmd_say(args) -> int:
    from .session import build_audio, build_tts
    cfg = load_config(args.config)
    tts = build_tts(cfg)
    audio = build_audio(cfg)
    text = " ".join(args.text)
    samples = tts.synthesize(text)
    print(f"tts: {len(samples)} samples = {len(samples) / tts.out_rate:.2f}s")
    if args.file:
        from .audio import write_wav
        write_wav(args.file, samples, tts.out_rate)
        print("wrote", args.file)
    else:
        audio.start()
        try:
            audio.write(samples)
        finally:
            audio.close()
    return 0


def _cmd_selftest(args) -> int:
    """Full offline loop: fake caller WAV -> VAD -> Groq STT -> LLM -> edge TTS -> wav."""
    import numpy as np
    from .audio import FileIO, resample, write_wav
    from .session import CallSession
    from .telephony import MockDialer
    from .tts import EdgeTts

    cfg = load_config(args.config)
    line = args.line or "Hello, I would like to book a table for four people at eight o'clock tonight."
    caller_voice = EdgeTts(args.caller_voice, "+0%", 24000)
    caller_24 = caller_voice.synthesize(line)
    caller_16 = resample(caller_24, 24000, cfg.audio.in_rate)
    pad = lambda s: np.zeros(int(cfg.audio.in_rate * s), dtype=np.float32)
    caller = np.concatenate([pad(0.4), caller_16, pad(1.2)])
    cfg.audio.in_rate = cfg.audio.in_rate
    cfg.call.idle_hangup_s = 1.2
    cfg.call.listen_timeout_s = 1.5
    audio = FileIO(caller, in_rate=cfg.audio.in_rate, out_rate=cfg.audio.out_rate)
    sess = CallSession(cfg, audio=audio, dialer=MockDialer())
    res = sess.run(number=None, greeting="Hello, this is Toby.")
    print(f"selftest: {len(res.turns)} turn(s), end_reason={res.end_reason}, {res.duration_s:.1f}s")
    for t in res.turns:
        print(f"  caller: {t.caller!r}")
        print(f"     bot: {t.bot!r}")
    if audio.spoken.size:
        write_wav(args.out, audio.spoken, cfg.audio.out_rate)
        print(f"bot audio -> {args.out} ({audio.spoken.size / cfg.audio.out_rate:.1f}s)")
    return 0 if res.turns else 1


def _cmd_watch(args) -> int:
    from .incoming import watch
    cfg = load_config(args.config)
    if args.interval:
        cfg.incoming.poll_s = args.interval
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    return watch(cfg, once=args.once)


def _cmd_mic_test(args) -> int:
    """BlackHole loopback round-trip — checks mic TCC + loopback in one go."""
    import time

    import numpy as np
    import sounddevice as sd

    sr = 48000
    dev_in = sd.query_devices(args.device, "input")["index"]
    dev_out = sd.query_devices(args.device, "output")["index"]
    out = sd.OutputStream(device=dev_out, channels=1, samplerate=sr, dtype="float32")
    inp = sd.InputStream(device=dev_in, channels=1, samplerate=sr, dtype="float32", blocksize=1440)
    out.start()
    inp.start()
    t = np.arange(int(sr * 1.0)) / sr
    tone = (0.3 * np.sin(2 * np.pi * 440 * t)).astype("float32")
    out.write(tone.reshape(-1, 1))
    time.sleep(0.3)
    rec = []
    end = time.time() + 2.0
    while time.time() < end:
        x, _ = inp.read(4800)
        rec.append(x[:, 0].copy())
    rec = np.concatenate(rec)
    print("mic-test %s peak %.3f rms %.3f" % (args.device, float(np.abs(rec).max()),
                                               float(np.sqrt((rec ** 2).mean()))))
    out.close()
    inp.close()
    return 0


def _cmd_listen_test(args) -> int:
    """Record a few seconds from a device and report its level (is the call audio arriving?)."""
    import numpy as np
    import sounddevice as sd

    sr = 48000
    dev_in = sd.query_devices(args.device, "input")["index"]
    x = sd.rec(int(sr * args.seconds), samplerate=sr, channels=1, device=dev_in, dtype="float32")
    sd.wait()
    print("listen-test %s %.1fs peak %.3f rms %.4f" % (args.device, args.seconds,
                                                      float(np.abs(x).max()),
                                                      float(np.sqrt((x ** 2).mean()))))
    return 0


def _cmd_record(args) -> int:
    """Record from the BlackHole input to a wav (debug: what is really arriving)."""
    import numpy as np
    import sounddevice as sd

    from .audio import write_wav

    sr = 48000
    dev_in = sd.query_devices(args.device, "input")["index"]
    x = sd.rec(int(sr * args.seconds), samplerate=sr, channels=1, device=dev_in, dtype="float32")
    sd.wait()
    write_wav(args.out, np.asarray(x).reshape(-1), sr)
    print("recorded %.1fs to %s (peak %.3f)" % (args.seconds, args.out, float(np.abs(x).max())))
    return 0


def _cmd_call(args) -> int:
    from .session import CallSession
    cfg = load_config(args.config)
    if args.max:
        cfg.call.max_seconds = args.max
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s", datefmt="%H:%M:%S")
    session = CallSession(cfg)
    if args.manual:
        from .telephony import MacDialer
        session.dialer = MacDialer(manual=True)
    greeting = args.greeting if args.greeting is not None else (cfg.call.greeting or None)
    if args.no_greeting:
        greeting = None
    res = session.run(number=args.number, greeting=greeting)
    print(f"call ended: {res.end_reason} after {res.duration_s:.1f}s, {len(res.turns)} turns")
    for t in res.turns:
        print(f"  caller: {t.caller}\n     bot: {t.bot}")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="pickup", description="AI phone-call pipeline")
    p.add_argument("--config", help="path to config.toml")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("doctor", help="check the environment").set_defaults(fn=_cmd_doctor)
    sub.add_parser("devices", help="list audio devices").set_defaults(fn=_cmd_devices)

    s = sub.add_parser("say", help="synthesize a phrase (play it, or write a wav with --file)")
    s.add_argument("text", nargs="+")
    s.add_argument("--file", help="write a wav instead of playing")
    s.set_defaults(fn=_cmd_say)

    t = sub.add_parser("selftest", help="offline end-to-end: fake caller wav -> stt -> llm -> tts -> wav")
    t.add_argument("--line", default=None, help="what the fake caller says")
    t.add_argument("--caller-voice", default="en-IN-PrabhatNeural")
    t.add_argument("--out", default="selftest_out.wav")
    t.set_defaults(fn=_cmd_selftest)

    w = sub.add_parser("watch", help="watch Phone.app for incoming calls and tell Hermes")
    w.add_argument("--once", action="store_true", help="print current phone state and exit")
    w.add_argument("--interval", type=float, default=None)
    w.set_defaults(fn=_cmd_watch)

    mt = sub.add_parser("mic-test", help="BlackHole loopback round-trip (checks mic TCC + loopback)")
    mt.add_argument("--device", default="BlackHole 2ch")
    mt.set_defaults(fn=_cmd_mic_test)

    lt = sub.add_parser("listen-test", help="record from a device and print its level")
    lt.add_argument("--device", default="BlackHole 2ch")
    lt.add_argument("--seconds", type=float, default=3.0)
    lt.set_defaults(fn=_cmd_listen_test)

    rt = sub.add_parser("record", help="record from BlackHole to a wav")
    rt.add_argument("--device", default="BlackHole 2ch")
    rt.add_argument("--seconds", type=float, default=8.0)
    rt.add_argument("--out", default="/tmp/pickup_record.wav")
    rt.set_defaults(fn=_cmd_record)

    c = sub.add_parser("call", help="place a real call and run the conversation")
    c.add_argument("number", help="E.164 number, e.g. +919876543210")
    c.add_argument("--greeting", default=None)
    c.add_argument("--max", type=float, default=None, help="max call seconds")
    c.add_argument("--manual", action="store_true", help="confirm the macOS call banner by hand")
    c.add_argument("--no-greeting", action="store_true")
    c.set_defaults(fn=_cmd_call)

    args = p.parse_args(argv)
    return int(args.fn(args))


if __name__ == "__main__":
    sys.exit(main())
