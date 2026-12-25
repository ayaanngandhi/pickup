"""Turn detection: an energy-gated utterance endpointing state machine.

Half-duplex v1: while the bot speaks we do not listen; when it is quiet we listen
for speech (RMS above ``energy`` for ``speech_start_blocks`` consecutive 20 ms
blocks), collect until ``silence_s`` of quiet, and drop anything shorter than
``min_speech_s``. No model, no dependencies beyond numpy.
"""
from __future__ import annotations

import time

import numpy as np

from .audio import AudioIO
from .config import VadConfig

BLOCK_S = 0.02  # 20 ms analysis block


def rms(block: np.ndarray) -> float:
    if block.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(block.astype(np.float64))) + 1e-12))


class Listener:
    def __init__(self, audio: AudioIO, cfg: VadConfig):
        self.audio = audio
        self.cfg = cfg
        self.block = max(1, int(round(audio.in_rate * BLOCK_S)))
        self.last_endpoint_s: float = 0.0

    def listen(self, timeout_s: float | None = None) -> np.ndarray | None:
        """Return one utterance (float32) or None if no speech started in ``timeout_s``."""
        self.last_endpoint_s = 0.0
        cfg = self.cfg
        block_frames = self.block
        silence_blocks = max(1, int(round(cfg.silence_s / BLOCK_S)))
        deadline = None if timeout_s is None else time.monotonic() + timeout_s

        lead: list[np.ndarray] = []   # recent blocks kept for the utterance lead-in
        buf: list[np.ndarray] = []
        loud_run = 0
        silent_run = 0
        speech_samples = 0
        speaking = False
        last_loud_t = 0.0

        while True:
            block = self.audio.read(block_frames)
            level = rms(block)

            if not speaking:
                if level >= cfg.energy:
                    loud_run += 1
                    lead.append(block)
                    if len(lead) > cfg.speech_start_blocks + 3:
                        lead = lead[-(cfg.speech_start_blocks + 3):]
                    if loud_run >= cfg.speech_start_blocks:
                        speaking = True
                        last_loud_t = time.monotonic()
                        buf = list(lead)
                        speech_samples = loud_run * block_frames
                        silent_run = 0
                        lead = []
                else:
                    loud_run = 0
                    lead.append(block)
                    lead = lead[-(cfg.speech_start_blocks + 3):]
                    if deadline is not None and time.monotonic() >= deadline:
                        return None
            else:
                buf.append(block)
                if level >= cfg.energy:
                    last_loud_t = time.monotonic()
                    silent_run = 0
                    speech_samples += block_frames
                else:
                    silent_run += 1
                    if silent_run >= silence_blocks:
                        if speech_samples / self.audio.in_rate >= cfg.min_speech_s:
                            self.last_endpoint_s = time.monotonic() - last_loud_t
                            return np.concatenate(buf).astype(np.float32)
                        # too short — probably a click; go back to waiting
                        speaking = False
                        buf, lead = [], []
                        loud_run = silent_run = speech_samples = 0
                if speaking and len(buf) * block_frames / self.audio.in_rate >= cfg.max_utterance_s:
                    self.last_endpoint_s = time.monotonic() - last_loud_t
                    return np.concatenate(buf).astype(np.float32)
