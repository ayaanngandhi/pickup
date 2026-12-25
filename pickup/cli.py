"""pickup CLI: doctor | devices | say | voices | use | brains | brain | selftest | call"""
from __future__ import annotations

import argparse
import json
import logging
import sys

from .config import load_config, update_config_file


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
    try:
        samples = tts.synthesize(text)
    finally:
        tts.close()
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


def _smoke_test_tts_backend(cfg, backend_id: str, out_wav: str | None = None,
                            strict: bool = False) -> tuple[str, str]:
    """Smoke-test a single TTS backend offline. Returns (status, detail) where status in PASS|SKIP|FAIL."""
    from .audio import write_wav
    from .session import build_tts
    from .tts import TTS_SPECS, check_tts_backend

    if backend_id == "silent":
        avail, reason = True, "ready"
    else:
        avail, reason = check_tts_backend(
            backend_id,
            worker_python=cfg.tts.worker_python,
            ref_audio=cfg.tts.ref_audio,
        )
    if not avail:
        return ("FAIL" if strict else "SKIP"), reason
    if backend_id == "edge":
        return "SKIP", "cloud backend (skipped in offline smoke test)"
    if backend_id in ("gemini_live_1", "gemini_live_duplex_1"):
        return "SKIP", "live S2S backend (skipped in offline TTS smoke test)"

    test_cfg = load_config(None)
    test_cfg.audio.out_rate = cfg.audio.out_rate
    test_cfg.tts.backend = backend_id
    test_cfg.tts.worker_python = cfg.tts.worker_python
    test_cfg.tts.ref_audio = cfg.tts.ref_audio
    spec = TTS_SPECS.get(backend_id)
    if spec:
        test_cfg.tts.voice = spec.default_voice
        test_cfg.tts.voice_hi = spec.default_voice_hi

    phrase = "हाँ बिल्कुल, मैं अभी कॉल करता हूँ।" if backend_id == "f5" else "Hello from Pickup."
    tts = build_tts(test_cfg)
    try:
        samples = tts.synthesize(phrase)
    except Exception as exc:
        return "FAIL", str(exc)
    finally:
        tts.close()
    if samples is None or len(samples) == 0:
        return "FAIL", "returned 0 samples"
    dur = len(samples) / float(tts.out_rate)
    if out_wav:
        write_wav(out_wav, samples, tts.out_rate)
    return "PASS", f"{len(samples)} samples ({dur:.2f}s @ {tts.out_rate} Hz)"


def _cmd_voices(args) -> int:
    from .tts import TTS_SPECS, check_tts_backend, format_menu_label

    cfg = load_config(args.config)
    current = cfg.tts.backend
    rows = []
    for spec_id, spec in TTS_SPECS.items():
        avail, reason = check_tts_backend(
            spec_id,
            worker_python=cfg.tts.worker_python,
            ref_audio=cfg.tts.ref_audio,
        )
        rows.append({
            "id": spec.id,
            "label": spec.label,
            "menu_label": format_menu_label(spec, avail, reason),
            "kind": spec.kind,
            "active": spec.id == current,
            "available": avail,
            "wired": spec.wired,
            "reason": reason,
            "default_voice": spec.default_voice,
            "default_voice_hi": spec.default_voice_hi,
            "notes": spec.notes,
        })

    if args.json:
        print(json.dumps({"current": current, "voices": rows}, indent=2))
        return 0

    for r in rows:
        mark = "*" if r["active"] else " "
        status = "ok" if r["available"] else r["reason"]
        print(f" {mark} {r['id']:<21} {r['label']:<22} [{r['kind']}]  {status}")

    if args.test:
        print("\nOffline TTS smoke tests:")
        failures = 0
        for r in rows:
            status, detail = _smoke_test_tts_backend(cfg, r["id"])
            print(f"  [{status:<4}] {r['id']:<21} {detail}")
            if status == "FAIL":
                failures += 1
        return 1 if failures else 0
    return 0


def _cmd_use(args) -> int:
    from .tts import TTS_SPECS, check_tts_backend

    target = args.id.strip()
    if target not in TTS_SPECS:
        valid = ", ".join(TTS_SPECS.keys())
        print(f"unknown voice/backend: {target!r} (valid: {valid})", file=sys.stderr)
        return 2
    spec = TTS_SPECS[target]
    cfg = load_config(args.config)
    updates = {"backend": spec.id}
    if not args.keep_voices and spec.kind == "tts":
        updates["voice"] = spec.default_voice
        updates["voice_hi"] = spec.default_voice_hi
    written = update_config_file({"tts": updates}, args.config)
    avail, reason = check_tts_backend(
        spec.id,
        worker_python=cfg.tts.worker_python,
        ref_audio=cfg.tts.ref_audio,
    )
    msg = f"tts.backend = {spec.id} ({spec.label}) -> {written}"
    if not avail:
        msg += f"  [WARNING: {reason}]"
    print(msg)
    return 0


def _cmd_brains(args) -> int:
    from .llm import BRAIN_SPECS, active_brain_id, brain_availability

    cfg = load_config(args.config)
    current = active_brain_id(cfg.llm)
    rows = []
    for spec_id, spec in BRAIN_SPECS.items():
        avail, reason = brain_availability(spec)
        if avail:
            menu_label = spec.label
        elif "needs " in reason:
            menu_label = f"{spec.label} (needs key)"
        elif "exhausted" in reason or "invalid" in reason:
            menu_label = f"{spec.label} ({reason})"
        else:
            menu_label = f"{spec.label} (not wired yet)"
        rows.append({
            "id": spec.id,
            "label": spec.label,
            "menu_label": menu_label,
            "backend": spec.backend,
            "model": spec.model,
            "active": spec.id == current,
            "available": avail,
            "wired": spec.wired,
            "reason": reason,
            "api_key_env": spec.api_key_env,
        })

    if args.json:
        print(json.dumps({"current": current, "brains": rows}, indent=2))
        return 0

    for r in rows:
        mark = "*" if r["active"] else " "
        status = "ok" if r["available"] else r["reason"]
        print(f" {mark} {r['id']:<21} {r['label']:<36} {status}")
    return 0


def _cmd_brain(args) -> int:
    from .llm import BRAIN_SPECS, brain_availability

    target = args.id.strip()
    if target not in BRAIN_SPECS:
        valid = ", ".join(BRAIN_SPECS.keys())
        print(f"unknown brain: {target!r} (valid: {valid})", file=sys.stderr)
        return 2
    spec = BRAIN_SPECS[target]
    # Load env file so availability check sees ~/.config/pickup/env
    load_config(args.config)
    updates: dict = {
        "backend": spec.backend,
        "api_key_env": spec.api_key_env,
        "model": spec.model,
    }
    if spec.base_url:
        updates["base_url"] = spec.base_url
    updates["session_id"] = spec.session_id
    updates["model_options"] = spec.model_options or {}
    updates["extra_body"] = spec.extra_body or {}
    written = update_config_file({"llm": updates}, args.config)
    avail, reason = brain_availability(spec)
    msg = f"llm = {spec.id} ({spec.label}) -> {written}"
    if not avail:
        msg += f"  [WARNING: {reason}]"
    print(msg)
    return 0


def _cmd_selftest(args) -> int:
    """Offline end-to-end loop (FileIO + ScriptedStt + EchoLlm + SilentTts), or --tts / --live."""
    import numpy as np
    from .audio import FileIO, resample, write_wav
    from .llm import EchoLlm
    from .session import CallSession
    from .stt import ScriptedStt
    from .telephony import MockDialer
    from .tts import EdgeTts, SilentTts

    cfg = load_config(args.config)

    if args.tts:
        status, detail = _smoke_test_tts_backend(cfg, args.tts, out_wav=args.out)
        print(f"selftest --tts {args.tts}: [{status}] {detail}")
        if status == "PASS" and args.out:
            print(f"tts audio -> {args.out}")
        return 1 if status == "FAIL" else 0

    line = args.line or "Hello, I would like to book a table for four people at eight o'clock tonight."

    if args.live:
        caller_voice = EdgeTts(args.caller_voice, "+0%", 24000)
        caller_24 = caller_voice.synthesize(line)
        caller_16 = resample(caller_24, 24000, cfg.audio.in_rate)
        pad = lambda s: np.zeros(int(cfg.audio.in_rate * s), dtype=np.float32)
        caller = np.concatenate([pad(0.4), caller_16, pad(1.2)])
        cfg.call.idle_hangup_s = 1.2
        cfg.call.listen_timeout_s = 1.5
        audio = FileIO(caller, in_rate=cfg.audio.in_rate, out_rate=cfg.audio.out_rate)
        sess = CallSession(cfg, audio=audio, dialer=MockDialer())
        res = sess.run(number=None, greeting="Hello, this is Toby.")
    else:
        sr = cfg.audio.in_rate
        t = np.arange(int(sr * 0.9), dtype=np.float32) / sr
        speech_tone = (0.2 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32)
        pad = lambda s: np.zeros(int(sr * s), dtype=np.float32)
        caller = np.concatenate([pad(0.3), speech_tone, pad(1.5)])
        cfg.vad.silence_s = 0.5
        cfg.call.idle_hangup_s = 1.0
        cfg.call.listen_timeout_s = 1.5
        audio = FileIO(caller, in_rate=sr, out_rate=cfg.audio.out_rate)
        sess = CallSession(
            cfg,
            audio=audio,
            stt=ScriptedStt([line]),
            llm=EchoLlm(),
            tts=SilentTts(cfg.audio.out_rate),
            dialer=MockDialer(),
        )
        res = sess.run(number=None, greeting="Hello, this is Toby.")

    print(f"selftest: {len(res.turns)} turn(s), end_reason={res.end_reason}, {res.duration_s:.1f}s")
    for turn in res.turns:
        print(f"  caller: {turn.caller!r}")
        print(f"     bot: {turn.bot!r}")
    if audio.spoken.size and args.out:
        write_wav(args.out, audio.spoken, cfg.audio.out_rate)
        print(f"bot audio -> {args.out} ({audio.spoken.size / cfg.audio.out_rate:.1f}s)")
    if res.log_dir:
        print(f"call log -> {res.log_dir}")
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
    import os
    from .session import CallSession, resolve_task_text

    cfg = load_config(args.config)
    if args.max:
        cfg.call.max_seconds = args.max
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s", datefmt="%H:%M:%S")

    task_text = ""
    if args.task:
        task_text = args.task.strip()
    elif args.task_file:
        task_text = resolve_task_text(task_file=args.task_file)
    else:
        task_text = resolve_task_text(cfg.call.task, cfg.call.task_file)

    session_id = (args.session or cfg.call.session or "").strip()

    session = CallSession(cfg)
    if args.manual:
        from .telephony import MacDialer
        session.dialer = MacDialer(manual=True)

    if args.no_greeting:
        greeting = ""
    elif args.greeting is not None:
        greeting = args.greeting
    elif task_text and "PICKUP_CALL_GREETING" not in os.environ:
        greeting = ""
    else:
        greeting = cfg.call.greeting

    res = session.run(number=args.number, greeting=greeting, task=task_text, session_id=session_id)
    print(f"call ended: {res.end_reason} after {res.duration_s:.1f}s, {len(res.turns)} turns")
    for t in res.turns:
        print(f"  caller: {t.caller}\n     bot: {t.bot}")
    if res.log_dir:
        print(f"call log -> {res.log_dir}")
    return 0


def _cmd_keys(args) -> int:
    from .keys import KeyRing

    cfg = load_config(args.config)
    ring = KeyRing(state_path=cfg.live.key_state_file or None)
    if getattr(args, "reset", None):
        cleared = ring.reset_key(args.reset, provider=args.provider)
        data = ring.status(provider=args.provider)
        if args.json:
            print(json.dumps({"reset": args.reset, "cleared": cleared, **data}, indent=2))
            return 0
        if cleared:
            print(f"cleared {cleared} key state entry(s)")
        else:
            print(f"no matching key state found for {args.reset!r}")
        return 0

    data = ring.status(provider=args.provider)
    if args.json:
        print(json.dumps(data, indent=2))
        return 0

    for prov in data["providers"]:
        print(f"{prov['label']} ({prov['healthy']}/{prov['total']} ok)")
        if not prov["keys"]:
            print(f"  (no keys set — set {prov['list_env']} or {prov['single_env']})")
            continue
        for k in prov["keys"]:
            mark = "*" if k["active"] else " "
            if k["status"] == "invalid":
                reason = k.get("reason") or "invalid key"
                print(f" {mark} {k['masked']}  invalid — {reason}")
            elif k["status"] == "exhausted":
                print(f" {mark} {k['masked']}  exhausted (reopens in {k['reopens_in']})")
            else:
                print(f" {mark} {k['masked']}  ok")
    return 0


def _cmd_calls(args) -> int:
    from .calllog import list_call_logs

    cfg = load_config(args.config)
    rows = list_call_logs(cfg, limit=args.limit)
    if args.json:
        print(json.dumps({"calls": rows}, indent=2))
        return 0
    if not rows:
        print("no call logs found")
        return 0
    for r in rows:
        num = r["number"] or "-"
        print(
            f"{r['name']}  [{r['storage']:<10}]  {num:<15} "
            f"{r['duration_s']:5.1f}s  turns={r['turn_count']}  {r['end_reason']:<13}  {r['path']}"
        )
    return 0


def _cmd_sync_calls(args) -> int:
    from .calllog import sync_local_calls_to_nas

    cfg = load_config(args.config)
    res = sync_local_calls_to_nas(cfg)
    if args.json:
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1
    if not res.get("ok"):
        print(f"sync-calls failed: {res.get('error') or res.get('errors')}", file=sys.stderr)
        return 1
    print(
        f"sync-calls -> {res.get('target')}: "
        f"copied={len(res.get('copied', []))} skipped={len(res.get('skipped', []))}"
    )
    for name in res.get("copied", []):
        print(f"  copied: {name}")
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

    v = sub.add_parser("voices", help="list available TTS/live backends and active selection")
    v.add_argument("--json", action="store_true", help="emit JSON (used by Pickup.app)")
    v.add_argument("--test", action="store_true", help="offline smoke-test all available local TTS backends")
    v.set_defaults(fn=_cmd_voices)

    for alias in ("use", "voice"):
        u = sub.add_parser(alias, help="switch active TTS backend in config.toml")
        u.add_argument("id", help="backend id: edge | kokoro | kitten | chatterbox | f5 | gemini_live_1 | gemini_live_duplex_1")
        u.add_argument("--keep-voices", action="store_true", help="keep existing tts.voice / tts.voice_hi")
        u.set_defaults(fn=_cmd_use)

    bs = sub.add_parser("brains", help="list available LLM/brain presets and active selection")
    bs.add_argument("--json", action="store_true", help="emit JSON (used by Pickup.app)")
    bs.set_defaults(fn=_cmd_brains)

    b = sub.add_parser("brain", help="switch active LLM/brain preset in config.toml")
    b.add_argument("id", help="brain id: gemini_live_1 | gemini_live_duplex_1 | hermes | nvidia")
    b.set_defaults(fn=_cmd_brain)

    ks = sub.add_parser("keys", help="show API key pools and quota/invalid state by provider")
    ks.add_argument("--json", action="store_true", help="emit JSON (used by Pickup.app)")
    ks.add_argument("--provider", default=None, help="filter to one provider id (e.g. gemini)")
    ks.add_argument("--reset", metavar="KEY", default=None, help="clear invalid/exhausted state for a key (masked, fingerprint, raw key, or 'all')")
    ks.set_defaults(fn=_cmd_keys)

    t = sub.add_parser("selftest", help="offline end-to-end loop (or --tts <backend> / --live)")
    t.add_argument("--line", default=None, help="what the fake caller says")
    t.add_argument("--caller-voice", default="en-IN-PrabhatNeural")
    t.add_argument("--tts", default=None, help="offline smoke-test a specific TTS backend")
    t.add_argument("--live", action="store_true", help="run networked selftest using Edge TTS + Groq + LLM")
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
    c.add_argument("--task", default=None, help="inline task briefing for the call")
    c.add_argument("--task-file", default=None, help="path to task briefing markdown/text file")
    c.add_argument("--session", default=None, help="initiating Hermes session id for ask_toby")
    c.add_argument("--max", type=float, default=None, help="max call seconds")
    c.add_argument("--manual", action="store_true", help="confirm the macOS call banner by hand")
    c.add_argument("--no-greeting", action="store_true")
    c.set_defaults(fn=_cmd_call)

    cl = sub.add_parser("calls", help="list recent call log folders")
    cl.add_argument("--json", action="store_true", help="emit JSON")
    cl.add_argument("--limit", type=int, default=20, help="max call folders to show")
    cl.set_defaults(fn=_cmd_calls)

    sc = sub.add_parser("sync-calls", help="copy local fallback call logs to NAS when available")
    sc.add_argument("--json", action="store_true", help="emit JSON")
    sc.set_defaults(fn=_cmd_sync_calls)

    args = p.parse_args(argv)
    return int(args.fn(args))


if __name__ == "__main__":
    sys.exit(main())
