"""Stage 2: preamble detection and full-frame decode inside longer recordings."""
import numpy as np
import pytest

import config
import decoder
from audio_io import read_wav, write_wav
from decoder import decode_recording, find_preamble
from encoder import encode_message, frame_duration_s
from framing import make_preamble

FS = config.SAMPLE_RATE


def _recording(text, lead_s, tail_s=0.5, noise=0.0, gain=1.0, seed=0, **kw):
    rng = np.random.default_rng(seed)
    frame = gain * encode_message(text, **kw)
    x = np.concatenate([np.zeros(int(lead_s * FS)), frame, np.zeros(int(tail_s * FS))])
    return x + noise * rng.standard_normal(len(x)), int(lead_s * FS)


@pytest.mark.parametrize("lead_s", [0.0, 0.37, 1.5, 3.0])
def test_preamble_found_after_silence(lead_s):
    x, true_start = _recording("hello", lead_s, noise=0.01)
    idx, score = find_preamble(x)
    assert idx is not None and abs(idx - true_start) <= 3 and score > 0.5


def test_no_preamble_in_pure_noise():
    rng = np.random.default_rng(1)
    idx, score = find_preamble(0.1 * rng.standard_normal(5 * FS))
    assert idx is None and score < config.PREAMBLE_THRESHOLD


def test_no_preamble_in_silence_or_short_input():
    assert find_preamble(np.zeros(3 * FS))[0] is None
    assert find_preamble(np.zeros(100))[0] is None


def test_preamble_not_confused_by_fsk_tones_only():
    from encoder import modulate
    from framing import text_to_bits
    assert find_preamble(modulate(text_to_bits("only tones, no chirp")))[0] is None


@pytest.mark.parametrize("text", ["H", "Hello SoundLink", "héllo ✓ 日本", "x" * 255])
def test_full_frame_round_trip(text):
    x, _ = _recording(text, lead_s=1.2, noise=0.005)
    r = decode_recording(x)
    assert r.status == decoder.OK and r.crc_ok and r.text == text
    assert "CRC            : PASS" in r.report()


@pytest.mark.parametrize("symbol_ms", [20, 50, 100])
def test_round_trip_each_symbol_duration(symbol_ms):
    x, _ = _recording("timing test", lead_s=0.8, noise=0.005, symbol_ms=symbol_ms)
    r = decode_recording(x, symbol_ms=symbol_ms)
    assert r.ok and r.text == "timing test"


def test_volume_independent():
    x, _ = _recording("quiet", lead_s=1.0, gain=0.02, noise=0.0002)
    assert decode_recording(x).text == "quiet"


def test_start_time_reported():
    x, _ = _recording("t", lead_s=2.0)
    assert decode_recording(x).start_time_s == pytest.approx(2.0, abs=0.001)


def test_corrupted_frame_never_prints_text():
    x, start = _recording("secret message", lead_s=1.0)
    # wipe out 40 symbols (far more than Hamming + interleaver can repair) with loud noise
    slot = int(0.06 * FS)
    body0 = start + len(make_preamble())
    rng = np.random.default_rng(3)
    a = body0 + 80 * slot        # inside the payload, after the length byte
    x[a:a + 40 * slot] = rng.standard_normal(40 * slot)
    r = decode_recording(x)
    assert r.status == decoder.CRC_FAIL and not r.crc_ok
    assert r.text is None and r.payload is None
    rep = r.report()
    assert "CORRUPTED — REVIEW" in rep and "secret" not in rep and "FAIL" in rep


def test_truncated_recording_is_incomplete():
    x, _ = _recording("a long enough message", lead_s=0.5)
    assert decode_recording(x[: int(1.5 * FS)]).status == decoder.INCOMPLETE
    assert decode_recording(x[: int(0.5 * FS) + len(make_preamble()) + 100]).status == decoder.INCOMPLETE


def test_wav_file_path(tmp_path):
    p = tmp_path / "m.wav"
    write_wav(p, encode_message("via wav", pad_silence=True))
    samples, _ = read_wav(p)
    assert decode_recording(samples).text == "via wav"


def test_effective_bitrate_matches_formula():
    x, _ = _recording("Hello", lead_s=0.5)
    r = decode_recording(x)
    assert r.duration_s == pytest.approx(frame_duration_s(5), abs=1e-6)
    assert r.effective_bitrate == pytest.approx(40 / frame_duration_s(5), rel=1e-6)
