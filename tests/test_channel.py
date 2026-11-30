import numpy as np
import pytest

import config
from channel_sim import add_awgn, apply_channel, random_gain, random_lead_silence, signal_power
from decoder import decode_recording
from encoder import encode_message


@pytest.mark.parametrize("snr", [20, 10, 0, -10])
def test_awgn_hits_requested_snr(snr):
    rng = np.random.default_rng(0)
    x = np.sin(2 * np.pi * 440 * np.arange(200000) / config.SAMPLE_RATE)
    noise = add_awgn(x, snr, rng) - x
    measured = 10 * np.log10(signal_power(x) / signal_power(noise))
    assert measured == pytest.approx(snr, abs=0.3)


def test_lead_silence_in_range_and_start_index():
    rng = np.random.default_rng(1)
    x = np.ones(1000)
    for _ in range(20):
        y, start = random_lead_silence(x, rng, 300, 2000)
        assert config.ms_to_samples(300) <= start <= config.ms_to_samples(2000)
        assert np.all(y[:start] == 0) and np.all(y[start:start + 1000] == 1)


def test_gain_range():
    rng = np.random.default_rng(2)
    g = [random_gain(np.ones(1), rng, 0.5, 1.0)[0] for _ in range(100)]
    assert 0.5 <= min(g) and max(g) <= 1.0


def test_apply_channel_start_matches_decoder():
    rng = np.random.default_rng(3)
    frame = encode_message("channel")
    rec, start = apply_channel(frame, 10, rng)
    r = decode_recording(rec)
    assert r.ok and r.text == "channel"
    assert r.start_time_s * config.SAMPLE_RATE == pytest.approx(start, abs=3)


def test_very_low_snr_fails_cleanly_never_wrong_text():
    rng = np.random.default_rng(4)
    frame = encode_message("do not trust me")
    for _ in range(10):
        rec, _ = apply_channel(frame, -30, rng)
        r = decode_recording(rec)
        assert r.text in (None, "do not trust me")      # failure is allowed, silent corruption is not
