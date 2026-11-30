"""Simulated acoustic channel: what the microphone hears, approximately.

Real rooms add background noise, an unknown delay before the message and an
unknown volume.  apply_channel() models those three things, plus (optionally)
one simple echo.  The burst functions model short disturbances that ruin a
run of neighbouring symbols (a click, a cough, a door slam); they work on the
CLEAN transmitted frame, before apply_channel().  Speaker/microphone frequency
response is NOT modelled -- see README "Known limitations".
"""
from __future__ import annotations

import numpy as np

import config
from encoder import modulate, slot_samples
from framing import make_preamble


def signal_power(x: np.ndarray) -> float:
    """Mean power (mean of x^2) of a signal."""
    return float(np.mean(np.square(x)))


def add_awgn(x: np.ndarray, snr_db: float, rng: np.random.Generator,
             power: float | None = None) -> np.ndarray:
    """Add white Gaussian noise so that  10*log10(P_signal / P_noise) = snr_db.

    `power` is the signal power to reference (default: of x itself).  Passing
    the power of the frame alone keeps the SNR definition independent of how
    much silence surrounds it.
    """
    p = signal_power(x) if power is None else power
    noise_power = p / (10.0 ** (snr_db / 10.0))
    return x + rng.normal(0.0, np.sqrt(noise_power), size=x.shape)


def random_lead_silence(x: np.ndarray, rng: np.random.Generator,
                        min_ms: float = 300, max_ms: float = 2000,
                        tail_ms: float = 500) -> tuple[np.ndarray, int]:
    """Prepend a random amount of silence (and append a little).

    Returns (padded signal, index where the original signal starts).
    """
    lead = config.ms_to_samples(rng.uniform(min_ms, max_ms))
    tail = config.ms_to_samples(tail_ms)
    return np.concatenate([np.zeros(lead), x, np.zeros(tail)]), lead


def random_gain(x: np.ndarray, rng: np.random.Generator,
                lo: float = 0.5, hi: float = 1.0) -> np.ndarray:
    """Slight volume change (speaker/mic level differs from run to run)."""
    return x * rng.uniform(lo, hi)


def add_echo(x: np.ndarray, delay_ms: float, gain_db: float = -10.0) -> np.ndarray:
    """Add one echo: a copy delayed by delay_ms and attenuated by gain_db.

    The output is longer than the input by the delay, so the echo tail is kept.
    A room's reverberation is many such copies; one is the simplest model.
    """
    d = config.ms_to_samples(delay_ms)
    out = np.zeros(len(x) + d)
    out[:len(x)] = x
    out[d:] += 10.0 ** (gain_db / 20.0) * x
    return out


def flip_symbols(frame: np.ndarray, bits, first: int, n: int, **timing) -> np.ndarray:
    """Worst-case burst: make symbols first..first+n-1 of the body arrive as the OPPOSITE bit.

    `bits` are the bits that were transmitted (as given to modulate()).  Each
    affected tone is replaced by the other tone.  `timing` = modulate() overrides
    (symbol_ms, guard_ms ...).  Returns a modified copy.
    """
    out = frame.copy()
    tone_n, slot_n = slot_samples(timing.get("symbol_ms"), timing.get("guard_ms"), timing.get("fs"))
    body0 = len(make_preamble(timing.get("fs")))
    for k in range(first, first + n):
        wrong = modulate([1 - int(bits[k])], **timing)[:tone_n]
        out[body0 + k * slot_n:body0 + k * slot_n + tone_n] = wrong
    return out


def add_noise_burst(frame: np.ndarray, rng: np.random.Generator, first: int, n: int,
                    strength: float = 15.0, band=(1500, 2700), **timing) -> np.ndarray:
    """Loud in-band noise over n consecutive symbol slots (a click or cough).

    The noise is band-limited to the region the decoder listens to and has
    `strength` times the RMS of the frame, so every affected bit becomes close
    to a coin flip (about half of them flip).  Returns a modified copy.
    """
    out = frame.copy()
    _, slot_n = slot_samples(timing.get("symbol_ms"), timing.get("guard_ms"), timing.get("fs"))
    a = len(make_preamble(timing.get("fs"))) + first * slot_n
    length = n * slot_n
    spec = np.fft.rfft(rng.standard_normal(length))
    freqs = np.fft.rfftfreq(length, 1.0 / config.SAMPLE_RATE)
    spec[(freqs < band[0]) | (freqs > band[1])] = 0
    noise = np.fft.irfft(spec, length)
    noise *= strength * np.sqrt(signal_power(frame)) / (np.sqrt(signal_power(noise)) + 1e-12)
    out[a:a + length] += noise
    return out


def apply_burst(frame: np.ndarray, bits, rng: np.random.Generator, burst_len: int,
                kind: str = "flip", **timing) -> tuple[np.ndarray, int]:
    """Put one burst of `burst_len` symbols at a random place in the body.

    kind="flip"  -> every affected symbol is inverted (deterministic worst case)
    kind="noise" -> loud in-band noise over those symbols (about half flip)
    Returns (new frame, index of the first affected symbol).
    """
    if burst_len <= 0:
        return frame, -1
    first = int(rng.integers(0, len(bits) - burst_len + 1))
    if kind == "flip":
        return flip_symbols(frame, bits, first, burst_len, **timing), first
    if kind == "noise":
        return add_noise_burst(frame, rng, first, burst_len, **timing), first
    raise ValueError(f"unknown burst kind {kind!r}")


def apply_channel(frame: np.ndarray, snr_db: float, rng: np.random.Generator,
                  gain=(0.5, 1.0), lead_ms=(300, 2000),
                  echo: tuple[float, float, float] | None = None) -> tuple[np.ndarray, int]:
    """Frame audio -> simulated microphone recording.

    Order: volume scaling, optional echo, random leading silence, then white
    noise over the whole recording at the requested SNR (relative to the scaled
    frame, echo included).  echo = (min_delay_ms, max_delay_ms, gain_db), e.g.
    (20, 80, -10), picks a random delay in that range.
    Returns (recording, true start index of the frame).
    """
    scaled = random_gain(frame, rng, *gain)
    if echo is not None:
        scaled = add_echo(scaled, rng.uniform(echo[0], echo[1]), echo[2])
    p = signal_power(scaled)
    padded, start = random_lead_silence(scaled, rng, *lead_ms)
    return add_awgn(padded, snr_db, rng, power=p), start
