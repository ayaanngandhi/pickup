"""Live smoke test of the three cloud pieces on the Mac (no audio device)."""
import os, sys, time
sys.path.insert(0, os.path.expanduser("~/projects/pickup"))
import numpy as np
from pickup.config import load_config
from pickup.tts import EdgeTts
from pickup.stt import GroqStt
from pickup.llm import ChatLlm

cfg = load_config()
print("config loaded:", cfg.tts.voice, cfg.llm.model)

t0 = time.time()
tts = EdgeTts(cfg.tts.voice, cfg.tts.rate, cfg.audio.out_rate)
wav = tts.synthesize("Hello, this is a test of the pickup phone pipeline.")
print(f"TTS ok: {len(wav)} samples = {len(wav)/cfg.audio.out_rate:.2f}s in {time.time()-t0:.2f}s; peak {float(np.abs(wav).max()):.3f}")

stt = GroqStt(os.environ.get(cfg.stt.api_key_env, ""), cfg.stt.model, cfg.stt.language, cfg.stt.prompt)
t0 = time.time()
text = stt.transcribe(wav, cfg.audio.out_rate)  # 24 kHz wav straight in
print(f"STT ok ({time.time()-t0:.2f}s):", repr(text))

llm = ChatLlm(cfg.llm.base_url, os.environ.get(cfg.llm.api_key_env, ""), cfg.llm.model, cfg.llm.system,
              headers=cfg.llm.headers)
t0 = time.time()
reply = llm.reply("Say hello in five words.")
print(f"LLM ok ({time.time()-t0:.2f}s):", repr(reply))
print("SMOKE PASS")
