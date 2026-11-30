"""SoundLink encoder: text -> bits -> Binary FSK audio.

Binary FSK in one sentence: to send a 0 we play a short tone at F0, to send a
1 we play a short tone at F1; the receiver just checks which frequency is
louder in each time slot.

Each slot is:  [ tone (SYMBOL_MS, faded in/out) ][ silence (GUARD_MS) ]
"""
from __future__ import annotations

import argparse

import numpy as np

import config
from audio_io import write_wav
from framing import (body_bit_count, build_body_bits, effective_depth, make_preamble,
                     text_to_bits)


def slot_samples(symbol_ms=None, guard_ms=None, fs=None) -> tuple[int, int]:
    """Return (tone_samples, slot_samples) for the given timing (config defaults)."""
    symbol_ms = config.SYMBOL_MS if symbol_ms is None else symbol_ms
    guard_ms = config.GUARD_MS if guard_ms is None else guard_ms
    fs = config.SAMPLE_RATE if fs is None else fs
    tone = config.ms_to_samples(symbol_ms, fs)
    return tone, tone + config.ms_to_samples(guard_ms, fs)


def raised_cosine_envelope(n: int, fade_n: int) -> np.ndarray:
    """Amplitude envelope: 0 -> 1 -> 0 with smooth half-cosine ramps.

    A tone that starts or stops abruptly makes a broadband "click" (a sudden
    jump spreads energy over all frequencies).  Easing the amplitude in and out
    with 0.5*(1 - cos(pi*t)) removes the jump.
    """
    env = np.ones(n)
    fade_n = min(fade_n, n // 2)
    if fade_n > 0:
        ramp = 0.5 * (1.0 - np.cos(np.pi * np.arange(fade_n) / fade_n))
        env[:fade_n] = ramp
        env[n - fade_n:] = ramp[::-1]
    return env


def modulate(bits, f0=None, f1=None, symbol_ms=None, guard_ms=None,
             fs=None, fade_ms=None, amplitude=None) -> np.ndarray:
    """Turn a bit array into BFSK audio (float64, peak = amplitude)."""
    f0 = config.F0 if f0 is None else f0
    f1 = config.F1 if f1 is None else f1
    fs = config.SAMPLE_RATE if fs is None else fs
    fade_ms = config.FADE_MS if fade_ms is None else fade_ms
    amplitude = config.AMPLITUDE if amplitude is None else amplitude

    bits = np.asarray(bits, dtype=np.uint8)
    tone_n, slot_n = slot_samples(symbol_ms, guard_ms, fs)
    t = np.arange(tone_n) / fs
    env = raised_cosine_envelope(tone_n, config.ms_to_samples(fade_ms, fs))
    tones = {0: amplitude * env * np.sin(2 * np.pi * f0 * t),
             1: amplitude * env * np.sin(2 * np.pi * f1 * t)}

    out = np.zeros(bits.size * slot_n)          # guard gaps stay zero (silence)
    for k, b in enumerate(bits):
        out[k * slot_n:k * slot_n + tone_n] = tones[int(b)]
    return out


def encode_bits_to_wav(bits, path, **overrides) -> np.ndarray:
    """Stage 1: modulate bits (no preamble / framing) and save a WAV."""
    samples = modulate(bits, **overrides)
    write_wav(path, samples)
    return samples


def add_silence(samples: np.ndarray, lead_ms=None, tail_ms=None, fs=None) -> np.ndarray:
    """Pad with silence before/after (gives the speaker time to wake up)."""
    fs = config.SAMPLE_RATE if fs is None else fs
    lead = config.ms_to_samples(config.LEAD_SILENCE_MS if lead_ms is None else lead_ms, fs)
    tail = config.ms_to_samples(config.TAIL_SILENCE_MS if tail_ms is None else tail_ms, fs)
    return np.concatenate([np.zeros(lead), samples, np.zeros(tail)])


def encode_message(text: str, hamming: bool | None = None, pad_silence: bool = False,
                   interleave: int | None = None, **overrides) -> np.ndarray:
    """Text -> full frame audio  [preamble][length][payload][CRC-16].

    hamming=None follows config.USE_HAMMING, interleave=None follows
    config.INTERLEAVE_DEPTH (0 = off; ignored without Hamming).  `overrides`
    (symbol_ms, guard_ms, f0, f1 ...) go to modulate().
    """
    hamming = config.USE_HAMMING if hamming is None else hamming
    depth = effective_depth(hamming, interleave)
    body = modulate(build_body_bits(text.encode("utf-8"), hamming, depth), **overrides)
    frame = np.concatenate([make_preamble(overrides.get("fs")), body])
    return add_silence(frame) if pad_silence else frame


def frame_duration_s(payload_len: int, symbol_ms=None, guard_ms=None, pad_silence=False,
                     hamming: bool | None = None, interleave: int | None = None) -> float:
    """Airtime of a frame, from config -- used for progress bars and bitrate."""
    hamming = config.USE_HAMMING if hamming is None else hamming
    depth = effective_depth(hamming, interleave)
    _, slot_n = slot_samples(symbol_ms, guard_ms)
    n = (config.ms_to_samples(config.PREAMBLE_MS)
         + body_bit_count(payload_len, hamming, depth) * slot_n)
    if pad_silence:
        n += config.ms_to_samples(config.LEAD_SILENCE_MS + config.TAIL_SILENCE_MS)
    return n / config.SAMPLE_RATE


def main() -> None:
    ap = argparse.ArgumentParser(description="Encode text into a SoundLink WAV.")
    ap.add_argument("text")
    ap.add_argument("-o", "--output", default="message.wav")
    ap.add_argument("--symbol-ms", type=float, default=None)
    ap.add_argument("--no-hamming", action="store_true",
                    help="disable Hamming(7,4) (the receiver's config must match)")
    ap.add_argument("--raw", action="store_true",
                    help="Stage 1 mode: bare FSK bits, no preamble/length/CRC")
    args = ap.parse_args()
    if args.raw:
        samples = encode_bits_to_wav(text_to_bits(args.text), args.output, symbol_ms=args.symbol_ms)
    else:
        samples = encode_message(args.text, hamming=False if args.no_hamming else None,
                                 pad_silence=True, symbol_ms=args.symbol_ms)
        write_wav(args.output, samples)
    print(f"wrote {args.output}: {len(samples) / config.SAMPLE_RATE:.2f} s")


if __name__ == "__main__":
    main()
