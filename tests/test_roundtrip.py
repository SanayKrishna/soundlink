"""Stage 1: clean offline round trip through a real WAV file."""
import numpy as np
import pytest
from scipy.io import wavfile

import config
from audio_io import read_wav, write_wav
from decoder import decode_stage1
from encoder import encode_bits_to_wav, modulate, slot_samples
from framing import text_to_bits

MESSAGES = ["H", "Hello SoundLink", "héllo ✓ 日本", "The quick brown fox " * 10]


@pytest.mark.parametrize("symbol_ms", [20, 50, 100])
@pytest.mark.parametrize("text", MESSAGES)
def test_wav_round_trip(tmp_path, text, symbol_ms):
    path = tmp_path / "message.wav"
    encode_bits_to_wav(text_to_bits(text), path, symbol_ms=symbol_ms)
    samples, fs = read_wav(path)
    assert fs == config.SAMPLE_RATE
    assert decode_stage1(samples, symbol_ms=symbol_ms) == text


def test_wav_format(tmp_path):
    path = tmp_path / "m.wav"
    encode_bits_to_wav(text_to_bits("format check"), path)
    fs, data = wavfile.read(path)
    assert fs == 44100
    assert data.dtype == np.int16 and data.ndim == 1          # mono, 16-bit
    assert 0.5 * 32767 < np.abs(data).max() < 32767           # loud but not clipped


def _peak_freq(x, fs):
    spec = np.abs(np.fft.rfft(x * np.hanning(len(x)), n=1 << 16))
    return np.fft.rfftfreq(1 << 16, 1 / fs)[spec.argmax()]


def test_bit_frequencies():
    out = modulate([0, 1])
    tone_n, slot_n = slot_samples()
    assert _peak_freq(out[:tone_n], config.SAMPLE_RATE) == pytest.approx(config.F0, abs=5)
    assert _peak_freq(out[slot_n:slot_n + tone_n], config.SAMPLE_RATE) == pytest.approx(config.F1, abs=5)


def test_guard_gap_is_silent_and_edges_are_faded():
    out = modulate([1, 1])
    tone_n, slot_n = slot_samples()
    assert np.all(out[tone_n:slot_n] == 0)                    # guard gap
    assert abs(out[0]) < 1e-9 and abs(out[tone_n - 1]) < 0.05  # starts/ends near zero (no click)
    assert np.abs(np.diff(out)).max() < 0.3                   # no sample-to-sample jumps


def test_decoder_ignores_edges_of_the_window():
    """Garbage in the outer 15% of each tone window must not change the decision."""
    bits = text_to_bits("edge")
    out = modulate(bits)
    tone_n, slot_n = slot_samples()
    rng = np.random.default_rng(0)
    margin = int(tone_n * 0.15) - 2
    for k in range(bits.size):
        s = k * slot_n
        out[s:s + margin] += 0.5 * rng.standard_normal(margin)
        out[s + tone_n - margin:s + tone_n] += 0.5 * rng.standard_normal(margin)
    assert decode_stage1(out) == "edge"
