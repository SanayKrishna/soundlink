"""SoundLink decoder: audio -> bits -> text.

For every time slot we ask "is there more energy at F0 or at F1?" and output
the louder one as the bit.  Energy at one frequency is measured with the
Goertzel idea: correlate the signal with a complex exponential at that
frequency (this is exactly one bin of the DFT, without computing the other
thousands of bins).

A full recording is decoded in three steps:
  1. find the chirp preamble by cross-correlation   -> where the message starts
  2. read the length byte                           -> how many symbols follow
  3. read the rest and verify the CRC               -> PASS or CORRUPTED
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass

import numpy as np
from scipy.signal import correlate

import config
from audio_io import read_wav
from encoder import slot_samples
from framing import (bits_to_bytes, bits_to_text, body_bit_count, deinterleave,
                     effective_depth, hamming74_decode, make_preamble, parse_body_bits)

# DecodeResult.status values
OK = "OK"                      # frame found and CRC passed
CRC_FAIL = "CRC_FAIL"          # frame found but corrupted
NO_PREAMBLE = "NO_PREAMBLE"    # no chirp found in the recording
INCOMPLETE = "INCOMPLETE"      # recording ends before the frame does
BAD_TEXT = "BAD_TEXT"          # CRC passed but payload is not valid UTF-8


def goertzel_energy(x: np.ndarray, freq: float, fs: int = config.SAMPLE_RATE) -> float:
    """Signal energy at `freq` Hz = |single DFT bin|^2 (what Goertzel computes)."""
    n = np.arange(len(x))
    return float(np.abs(np.sum(x * np.exp(-2j * np.pi * freq * n / fs))) ** 2)


def analysis_window(symbol_ms=None, guard_ms=None, fs=None,
                    analysis_fraction=None) -> tuple[int, int, int]:
    """Return (margin, window_len, slot_len) in samples for the central-70% rule."""
    frac = config.ANALYSIS_FRACTION if analysis_fraction is None else analysis_fraction
    tone_n, slot_n = slot_samples(symbol_ms, guard_ms, fs)
    margin = int(round(tone_n * (1.0 - frac) / 2.0))
    return margin, tone_n - 2 * margin, slot_n


def demodulate_bits(samples, start: int, n_bits: int, f0=None, f1=None,
                    symbol_ms=None, guard_ms=None, fs=None,
                    analysis_fraction=None) -> tuple[np.ndarray, np.ndarray]:
    """Decide n_bits bits, slot by slot, starting at sample index `start`.

    Returns (bits, log_ratio) where log_ratio = ln(E1/E0): positive means "1",
    and its magnitude says how confident the decision was.

    Only the CENTRAL part (default 70%) of each tone window is analysed.  The
    edges contain the fade ramps and, in a real room, the smeared echo of the
    previous tone, so ignoring them gives cleaner decisions.
    """
    f0 = config.F0 if f0 is None else f0
    f1 = config.F1 if f1 is None else f1
    fs = config.SAMPLE_RATE if fs is None else fs
    margin, win_n, slot_n = analysis_window(symbol_ms, guard_ms, fs, analysis_fraction)

    samples = np.asarray(samples, dtype=np.float64)
    starts = start + np.arange(n_bits) * slot_n + margin
    if n_bits and starts[-1] + win_n > len(samples):
        raise ValueError("recording ends before the last requested symbol")

    # Stack every analysis window as one row, apply a Hann window (reduces
    # spectral leakage), then project onto both reference tones at once.
    idx = starts[:, None] + np.arange(win_n)[None, :]
    frames = samples[idx] * np.hanning(win_n)[None, :]
    n = np.arange(win_n)
    ref0 = np.exp(-2j * np.pi * f0 * n / fs)
    ref1 = np.exp(-2j * np.pi * f1 * n / fs)
    e0 = np.abs(frames @ ref0) ** 2
    e1 = np.abs(frames @ ref1) ** 2

    log_ratio = np.log((e1 + 1e-12) / (e0 + 1e-12))
    return (e1 > e0).astype(np.uint8), log_ratio


def slots_available(n_samples: int, start: int, **cfg) -> int:
    """How many whole symbols starting at `start` fit inside the recording."""
    margin, win_n, slot_n = analysis_window(cfg.get("symbol_ms"), cfg.get("guard_ms"),
                                            cfg.get("fs"), cfg.get("analysis_fraction"))
    room = n_samples - start - margin - win_n
    return 0 if room < 0 else room // slot_n + 1


def find_preamble(samples, threshold=None, fs=None) -> tuple[int | None, float]:
    """Locate the chirp preamble by normalised cross-correlation.

    Slide the known chirp along the recording and, at each position, measure
    how well they match.  Dividing by the local signal energy turns the raw
    correlation into a score between 0 and 1 that does not depend on volume,
    so one threshold works for quiet and loud recordings.

    Returns (index of the first preamble sample or None, best score).
    """
    threshold = config.PREAMBLE_THRESHOLD if threshold is None else threshold
    x = np.asarray(samples, dtype=np.float64)
    tmpl = make_preamble(fs)
    if len(x) < len(tmpl):
        return None, 0.0

    corr = correlate(x, tmpl, mode="valid", method="fft")      # one value per start position
    energy = np.concatenate([[0.0], np.cumsum(x * x)])          # running sum of x^2
    local = np.sqrt(np.maximum(energy[len(tmpl):] - energy[:-len(tmpl)], 0.0))
    score = np.abs(corr) / (local * np.linalg.norm(tmpl) + 1e-9)

    best = int(np.argmax(score))
    return (best if score[best] >= threshold else None), float(score[best])


def read_body_bits(samples, body_start: int, payload_len: int, hamming: bool | None = None,
                   interleave: int | None = None, **cfg) -> tuple[np.ndarray, int]:
    """Demodulate the frame body for a payload of known length.

    Receiver order: demodulate -> DE-INTERLEAVE -> Hamming decode.
    Returns (length+payload+CRC bits after error correction, corrections made).
    """
    hamming = config.USE_HAMMING if hamming is None else hamming
    depth = effective_depth(hamming, interleave)
    bits, _ = demodulate_bits(samples, body_start, body_bit_count(payload_len, hamming, depth), **cfg)
    if not hamming:
        return bits, 0
    data, fixed = hamming74_decode(deinterleave(bits, depth))
    return data[:8 * (config.LENGTH_BYTES + payload_len + 2)], fixed       # drop padding nibbles


@dataclass
class DecodeResult:
    status: str
    text: str | None = None              # ONLY set when the CRC passed
    payload: bytes | None = None         # same rule
    crc_ok: bool = False
    corrections: int = 0                 # Hamming corrections (Stage 4)
    start_time_s: float | None = None    # where the preamble begins in the recording
    score: float = 0.0                   # preamble correlation score
    body_bits: np.ndarray | None = None  # decoded length+payload+CRC bits (for BER)
    n_payload_bytes: int = 0
    duration_s: float = 0.0              # airtime of the frame, preamble included
    effective_bitrate: float = 0.0       # payload bits per second of airtime

    @property
    def ok(self) -> bool:
        return self.status == OK

    def report(self) -> str:
        """Human-readable summary.  Never shows text unless the CRC passed."""
        if self.status == NO_PREAMBLE:
            return f"NO PREAMBLE FOUND (best score {self.score:.2f}, need {config.PREAMBLE_THRESHOLD})"
        lines = [f"Detected start : {self.start_time_s:.3f} s (preamble score {self.score:.2f})"]
        if self.status == INCOMPLETE:
            lines.append("INCOMPLETE -- the recording ended before the frame did")
            return "\n".join(lines)
        lines.append(f"Bitrate        : {self.effective_bitrate:.1f} bps effective "
                     f"({self.n_payload_bytes} payload bytes in {self.duration_s:.2f} s)")
        lines.append(f"Corrections    : {self.corrections}")
        if self.ok:
            lines.append("CRC            : PASS")
            lines.append(f"Message        : {self.text}")
        else:
            lines.append("CRC            : FAIL")
            lines.append("CORRUPTED — REVIEW")
        return "\n".join(lines)


def decode_recording(samples, hamming: bool | None = None, interleave: int | None = None,
                     **cfg) -> DecodeResult:
    """Full receive chain: find preamble -> read length -> read body -> check CRC.

    hamming=None follows config.USE_HAMMING, interleave=None follows
    config.INTERLEAVE_DEPTH.  `cfg` (symbol_ms, guard_ms, f0, f1, ...) overrides
    config for experiments.
    """
    hamming = config.USE_HAMMING if hamming is None else hamming
    depth = effective_depth(hamming, interleave)
    fs = cfg.get("fs") or config.SAMPLE_RATE
    idx, score = find_preamble(samples, fs=cfg.get("fs"))
    if idx is None:
        return DecodeResult(NO_PREAMBLE, score=score)

    preamble_n = len(make_preamble(cfg.get("fs")))
    body_start = idx + preamble_n                          # first symbol follows the chirp
    base = dict(start_time_s=idx / fs, score=score)
    avail = slots_available(len(samples), body_start, **cfg)

    # 1) the length byte tells us how many more symbols to read
    # bits on the air that carry the length byte: 8 plain, 14 with Hamming, or the
    # whole first interleaver group (depth codewords) when interleaving
    n_len = 7 * depth if depth else (14 if hamming else 8)
    if avail < n_len:
        return DecodeResult(INCOMPLETE, **base)
    raw_len, _ = demodulate_bits(samples, body_start, n_len, **cfg)
    length_bits = hamming74_decode(deinterleave(raw_len, depth))[0] if hamming else raw_len
    payload_len = bits_to_bytes(length_bits[:8])[0]
    n_bits = body_bit_count(payload_len, hamming, depth)
    _, _, slot_n = analysis_window(cfg.get("symbol_ms"), cfg.get("guard_ms"), cfg.get("fs"))
    duration = (preamble_n + n_bits * slot_n) / fs
    if avail < n_bits:                                      # length known, rest not yet recorded
        return DecodeResult(INCOMPLETE, n_payload_bytes=payload_len, duration_s=duration, **base)

    # 2) read the whole body and verify the CRC
    bits, corrections = read_body_bits(samples, body_start, payload_len, hamming, depth, **cfg)
    frame = parse_body_bits(bits)
    common = dict(base, body_bits=bits, corrections=corrections,
                  n_payload_bytes=payload_len, duration_s=duration,
                  effective_bitrate=8 * payload_len / duration)
    if not frame.crc_ok:
        return DecodeResult(CRC_FAIL, **common)            # no text, no payload: nothing to trust
    try:
        text = frame.payload.decode("utf-8")
    except UnicodeDecodeError:
        return DecodeResult(BAD_TEXT, **common)
    return DecodeResult(OK, text=text, payload=frame.payload, crc_ok=True, **common)


def decode_stage1(samples, start: int = 0, **cfg) -> str:
    """Stage 1: a recording that is nothing but FSK slots -> text.

    No framing, so we decode every complete slot and drop leftover bits that
    do not fill a whole byte.
    """
    _, _, slot_n = analysis_window(cfg.get("symbol_ms"), cfg.get("guard_ms"), cfg.get("fs"))
    n_bits = (len(samples) - start) // slot_n
    n_bits -= n_bits % 8
    bits, _ = demodulate_bits(samples, start, n_bits, **cfg)
    return bits_to_text(bits)


def utf8_stdout() -> None:
    """Windows consoles default to a legacy code page; make the em dash in
    'CORRUPTED — REVIEW' (and decoded text) print correctly."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def main() -> None:
    utf8_stdout()
    ap = argparse.ArgumentParser(description="Decode a SoundLink WAV.")
    ap.add_argument("wav")
    ap.add_argument("--symbol-ms", type=float, default=None)
    ap.add_argument("--raw", action="store_true", help="Stage 1 mode: bare FSK, no framing")
    args = ap.parse_args()
    samples, _ = read_wav(args.wav)
    if args.raw:
        print(decode_stage1(samples, symbol_ms=args.symbol_ms))
    else:
        print(decode_recording(samples, symbol_ms=args.symbol_ms).report())


if __name__ == "__main__":
    main()
