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


def _cmd_call(args) -> int:
    from .session import CallSession
    cfg = load_config(args.config)
    if args.max:
        cfg.call.max_seconds = args.max
    if args.no_greeting:
        cfg.call.greeting = ""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s", datefmt="%H:%M:%S")
    session = CallSession(cfg)
    if args.manual:
        from .telephony import MacDialer
        session.dialer = MacDialer(manual=True)
    res = session.run(number=args.number, greeting=cfg.call.greeting or None)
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
