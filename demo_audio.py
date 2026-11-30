"""Simulated speaker + microphone for `python app.py --demo`.

Lets the web UI be exercised (and screenshotted) on a machine without a second
laptop: "playing" just waits for the audio's duration, and the "microphone"
replays the last sent message through channel_sim (noise, random lead silence,
volume) in real time.  Only the sounddevice calls are replaced; encoding,
decoding and the UI code are the real ones.
"""
from __future__ import annotations

import threading
import time

import numpy as np

import audio_io
import config
from channel_sim import apply_channel
from encoder import encode_message

state = {"text": "Hello", "corrupt": False, "snr": 12.0}
_stop = threading.Event()


def set_text(text: str) -> None:
    state["text"] = text


def demo_play(samples, device=None, blocking: bool = True) -> None:
    _stop.clear()
    end = time.time() + len(samples) / config.SAMPLE_RATE
    while time.time() < end and not _stop.is_set():
        time.sleep(0.02)


def demo_stop() -> None:
    _stop.set()


class DemoRecorder:
    """Same interface as audio_io.Recorder, fed by a pre-rendered recording."""

    def __init__(self, device=None):
        rng = np.random.default_rng()
        frame = encode_message(state["text"])
        rec, start = apply_channel(frame, state["snr"], rng, lead_ms=(2200, 2800))
        if state["corrupt"]:                       # wipe a stretch of the payload with loud noise
            a = start + config.ms_to_samples(config.PREAMBLE_MS + 2500)
            rec[a:a + config.ms_to_samples(1500)] = rng.normal(0, 0.3, config.ms_to_samples(1500))
        self._rec = np.concatenate([rec, rng.normal(0, 0.003, config.SAMPLE_RATE * 2)])
        self.level = 0.0
        self.t0 = 0.0

    def start(self) -> None:
        self.t0 = time.time()

    @property
    def elapsed(self) -> float:
        return time.time() - self.t0

    def samples(self) -> np.ndarray:
        n = min(len(self._rec), int(self.elapsed * config.SAMPLE_RATE))
        tail = self._rec[max(0, n - 2205):n]
        self.level = audio_io.rms(tail)
        return self._rec[:n]

    def tail(self, n: int) -> np.ndarray:
        return self.samples()[-n:]

    def stop(self) -> np.ndarray:
        return self.samples()


def install(corrupt: bool = False) -> None:
    """Swap the real device functions for the simulated ones."""
    state["corrupt"] = corrupt
    audio_io.Recorder = DemoRecorder
    audio_io.play = demo_play
    audio_io.stop_playback = demo_stop
