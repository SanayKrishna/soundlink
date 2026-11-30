"""Block interleaver, burst/echo channel models, and the logged burst failure as a regression test."""
import numpy as np
import pytest

import config
import decoder
from channel_sim import add_echo, add_noise_burst, apply_burst, apply_channel, flip_symbols
from decoder import decode_recording
from encoder import encode_message, frame_duration_s
from framing import (FramingError, body_bit_count, build_body_bits, deinterleave,
                     effective_depth, hamming74_decode, hamming74_encode, interleave_bits,
                     parse_body_bits)

DEPTH = 7
# codeword counts whose last group is a full-size one, so a burst of up to DEPTH is always safe
SAFE_SIZES = [7, 14, 15, 20, 21, 34, 46, 70]


def _codewords(n_cw, seed=0):
    data = np.random.default_rng(seed).integers(0, 2, 4 * n_cw).astype(np.uint8)
    return data, hamming74_encode(data)


# ------------------------------------------------------------------ interleaver

@pytest.mark.parametrize("n_cw", [1, 3, 7, 8, 13, 14, 15, 20, 34, 46, 100])
@pytest.mark.parametrize("depth", [2, 4, 7, 10])
def test_round_trip(n_cw, depth):
    _, code = _codewords(n_cw)
    sent = interleave_bits(code, depth)
    assert sent.size == code.size
    assert deinterleave(sent, depth).tolist() == code.tolist()


def test_actually_reorders_and_depth_off_is_identity():
    _, code = _codewords(14)
    assert interleave_bits(code, DEPTH).tolist() != code.tolist()
    for off in (0, 1):
        assert interleave_bits(code, off).tolist() == code.tolist()
        assert deinterleave(code, off).tolist() == code.tolist()


def test_known_layout_7x7():
    """Codeword i is a row of a 7x7 table; bits are sent column by column."""
    code = (np.arange(49) % 2).astype(np.uint8)
    assert interleave_bits(code, DEPTH).tolist() == code.reshape(7, 7).T.reshape(-1).tolist()
    # position check with distinguishable values: the first bits sent are bit 0 of codewords 0, 1, 2 ...
    idx = np.arange(49)
    assert idx.reshape(7, 7).T.reshape(-1)[:3].tolist() == [0, 7, 14]


def test_rejects_partial_codewords():
    with pytest.raises(FramingError):
        interleave_bits([1, 0, 1], DEPTH)
    with pytest.raises(FramingError):
        deinterleave([1, 0, 1], DEPTH)


@pytest.mark.parametrize("n_cw", SAFE_SIZES)
def test_any_burst_up_to_depth_is_fully_corrected(n_cw):
    """Flip L adjacent ON-THE-AIR bits (L = 1..depth) at EVERY position: all data comes back."""
    data, code = _codewords(n_cw, seed=n_cw)
    sent = interleave_bits(code, DEPTH)
    for length in range(1, DEPTH + 1):
        for start in range(0, sent.size - length + 1):
            rx = sent.copy()
            rx[start:start + length] ^= 1
            decoded, fixed = hamming74_decode(deinterleave(rx, DEPTH))
            assert decoded.tolist() == data.tolist(), (n_cw, length, start)
            assert fixed == length


def test_without_interleaver_the_same_two_bit_burst_fails():
    data, code = _codewords(20, seed=1)
    rx = code.copy()
    rx[7 * 5 + 2] ^= 1
    rx[7 * 5 + 3] ^= 1                                       # two adjacent errors, one block
    assert hamming74_decode(rx)[0].tolist() != data.tolist()


def test_burst_longer_than_depth_can_still_fail():
    data, code = _codewords(46, seed=2)
    sent = interleave_bits(code, DEPTH)
    rx = sent.copy()
    rx[100:100 + 2 * DEPTH + 1] ^= 1                          # 15 adjacent bits > two per codeword
    assert hamming74_decode(deinterleave(rx, DEPTH))[0].tolist() != data.tolist()


# ------------------------------------------------------------------ frame level

def test_effective_depth_rules():
    assert effective_depth(False, 7) == 0                    # needs Hamming
    assert effective_depth(True, 0) == 0 and effective_depth(True, 1) == 0
    assert effective_depth(True, 7) == 7
    assert effective_depth(True) == config.INTERLEAVE_DEPTH if config.INTERLEAVE_DEPTH > 1 else 0


def test_default_depth_is_seven():
    assert config.INTERLEAVE_DEPTH == 7


@pytest.mark.parametrize("payload", [b"", b"a", b"Hello", b"Hello SoundLink", bytes(range(100))])
def test_frame_bits_round_trip(payload):
    sent = build_body_bits(payload, hamming=True, interleave=DEPTH)
    assert sent.size == body_bit_count(len(payload), True, DEPTH)
    data, fixed = hamming74_decode(deinterleave(sent, DEPTH))
    fr = parse_body_bits(data[:8 * (1 + len(payload) + 2)])
    assert fr.crc_ok and fr.payload == payload and fixed == 0


def test_empty_payload_is_padded_to_one_group_only():
    assert body_bit_count(0, True, DEPTH) == 49 and body_bit_count(0, True, 0) == 42
    assert body_bit_count(20, True, DEPTH) == body_bit_count(20, True, 0)   # no extra airtime normally


def test_airtime_unchanged_for_normal_messages():
    assert frame_duration_s(15, hamming=True, interleave=DEPTH) == frame_duration_s(15, hamming=True, interleave=0)


@pytest.mark.parametrize("text", ["", "a", "Hi", "Hello SoundLink", "héllo ✓ 日本", "x" * 255])
def test_audio_round_trip_with_interleaver(text):
    rec = np.concatenate([np.zeros(20000), encode_message(text, hamming=True, interleave=DEPTH), np.zeros(9000)])
    r = decode_recording(rec, hamming=True, interleave=DEPTH)
    assert r.ok and r.text == text and r.corrections == 0


def test_default_settings_use_interleaver_and_mismatch_fails_safely():
    rec = np.concatenate([np.zeros(20000), encode_message("mismatch check"), np.zeros(9000)])
    assert decode_recording(rec).text == "mismatch check"                       # config on both sides
    assert decode_recording(rec, interleave=0).text is None                      # receiver without interleaver


# ------------------------------------------------------------------ channel models

def test_echo_is_delayed_and_attenuated():
    x = np.zeros(5000)
    x[100] = 1.0
    y = add_echo(x, delay_ms=20, gain_db=-10)
    d = config.ms_to_samples(20)
    assert len(y) == len(x) + d and y[100] == 1.0
    assert y[100 + d] == pytest.approx(10 ** (-10 / 20))


def test_flip_symbols_inverts_exactly_the_chosen_bits():
    from framing import make_preamble
    bits = build_body_bits(b"flip me")
    frame = encode_message("flip me", hamming=False)
    bad = flip_symbols(frame, bits, first=10, n=3)
    rx = np.concatenate([np.zeros(1000), bad, np.zeros(5000)])
    got, _ = decoder.demodulate_bits(rx, 1000 + len(make_preamble()), len(bits))
    wrong = np.nonzero(got != bits)[0]
    assert wrong.tolist() == [10, 11, 12]


def test_noise_burst_stays_inside_its_symbols():
    rng = np.random.default_rng(0)
    frame = encode_message("noise burst", hamming=False)
    bad = add_noise_burst(frame, rng, first=5, n=4)
    diff = np.nonzero(bad != frame)[0]
    from encoder import slot_samples
    from framing import make_preamble
    _, slot_n = slot_samples()
    a = len(make_preamble()) + 5 * slot_n
    assert diff.min() >= a and diff.max() < a + 4 * slot_n


def test_apply_burst_position_and_length():
    rng = np.random.default_rng(4)
    bits = build_body_bits(b"0123456789")
    frame = encode_message("0123456789", hamming=False)
    for n in (1, 5, 14):
        _, first = apply_burst(frame, bits, rng, n, "flip")
        assert 0 <= first <= len(bits) - n
    assert apply_burst(frame, bits, rng, 0)[1] == -1
    with pytest.raises(ValueError):
        apply_burst(frame, bits, rng, 2, "bogus")


def test_apply_channel_with_echo_is_longer_and_still_decodes():
    rng = np.random.default_rng(5)
    frame = encode_message("echo test")
    plain, _ = apply_channel(frame, 20, np.random.default_rng(5), lead_ms=(500, 500))
    echoed, _ = apply_channel(frame, 20, rng, lead_ms=(500, 500), echo=(20, 80, -10))
    assert len(echoed) > len(plain)
    ok = 0
    for seed in range(6):
        rec, _ = apply_channel(frame, 20, np.random.default_rng(seed), echo=(20, 80, -10))
        ok += decode_recording(rec).text == "echo test"
    assert ok == 6                                       # a -10 dB echo does not hurt


# ------------------------------------------------------------------ the logged failure

def _logged_failure_recording(interleave):
    """'Hello SoundLink' with Hamming; the two ADJACENT on-air bits 123 and 124 are damaged,
    exactly as in the failed over-the-air run (observations.md, Stage 5)."""
    h = True
    sent = build_body_bits(b"Hello SoundLink", h, effective_depth(h, interleave))
    frame = encode_message("Hello SoundLink", hamming=h, interleave=interleave)
    bad = flip_symbols(frame, sent, first=123, n=2)
    return np.concatenate([np.zeros(30000), bad, np.zeros(20000)])


def test_regression_logged_burst_failure_now_decodes():
    rec = _logged_failure_recording(interleave=DEPTH)
    r = decode_recording(rec, hamming=True, interleave=DEPTH)
    assert r.status == decoder.OK and r.crc_ok and r.text == "Hello SoundLink"
    assert r.corrections == 2                            # two bits repaired, one in each of two blocks


def test_regression_same_damage_defeats_plain_hamming():
    """Control: this is the failure that was observed (CRC FAIL, no text)."""
    rec = _logged_failure_recording(interleave=0)
    r = decode_recording(rec, hamming=True, interleave=0)
    assert r.status == decoder.CRC_FAIL and r.text is None
