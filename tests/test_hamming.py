import itertools

import numpy as np
import pytest

import config
import decoder
from channel_sim import apply_channel
from decoder import decode_recording
from encoder import encode_message
from framing import (FramingError, body_bit_count, build_body_bits, hamming74_decode,
                     hamming74_encode, parse_body_bits)


def _nibbles():
    return [np.array(b, dtype=np.uint8) for b in itertools.product([0, 1], repeat=4)]


@pytest.mark.parametrize("nib", _nibbles())
def test_clean_round_trip_every_nibble(nib):
    data, fixed = hamming74_decode(hamming74_encode(nib))
    assert data.tolist() == nib.tolist() and fixed == 0


@pytest.mark.parametrize("nib", _nibbles())
@pytest.mark.parametrize("pos", range(7))
def test_every_single_bit_error_is_corrected_and_counted(nib, pos):
    code = hamming74_encode(nib).copy()
    code[pos] ^= 1
    data, fixed = hamming74_decode(code)
    assert data.tolist() == nib.tolist() and fixed == 1


def test_known_codeword():
    # d = 1011 -> p1=1^0^1=0, p2=1^1^1=1, p3=0^1^1=0 -> 0 1 1 0 0 1 1
    assert hamming74_encode([1, 0, 1, 1]).tolist() == [0, 1, 1, 0, 0, 1, 1]


def test_length_is_seven_quarters():
    assert hamming74_encode(np.zeros(40, dtype=np.uint8)).size == 70


def test_multiple_blocks_each_corrected_independently():
    bits = np.random.default_rng(0).integers(0, 2, 64).astype(np.uint8)
    code = hamming74_encode(bits)
    for block in range(0, code.size, 7):            # one error in EVERY block
        code[block + (block // 7) % 7] ^= 1
    data, fixed = hamming74_decode(code)
    assert data.tolist() == bits.tolist() and fixed == code.size // 7


def test_two_errors_in_a_block_are_not_silently_clean():
    nib = np.array([1, 0, 1, 1], dtype=np.uint8)
    code = hamming74_encode(nib).copy()
    code[0] ^= 1
    code[4] ^= 1
    data, fixed = hamming74_decode(code)
    assert fixed == 1 and data.tolist() != nib.tolist()      # miscorrected: this is what the CRC is for


def test_bad_lengths():
    with pytest.raises(FramingError):
        hamming74_encode([1, 0, 1])
    with pytest.raises(FramingError):
        hamming74_decode([1, 0, 1, 0])


def test_body_bit_count_with_hamming():
    assert body_bit_count(5) == 64 and body_bit_count(5, hamming=True) == 112
    assert build_body_bits(b"Hello", hamming=True).size == 112


def test_frame_survives_one_flip_per_block_end_to_end():
    """Flip one bit in every 7-bit block of the transmitted body; the frame must still pass."""
    payload = b"Hamming works"
    coded = build_body_bits(payload, hamming=True).copy()
    for block in range(0, coded.size, 7):
        coded[block + 3] ^= 1
    data, fixed = hamming74_decode(coded)
    fr = parse_body_bits(data)
    assert fr.crc_ok and fr.payload == payload and fixed == coded.size // 7


def test_decode_reports_corrections_over_a_noisy_channel():
    rng = np.random.default_rng(11)
    frame = encode_message("count my corrections", hamming=True, symbol_ms=20)
    total = 0
    for _ in range(15):
        rec, _ = apply_channel(frame, -15, rng)
        r = decode_recording(rec, hamming=True, symbol_ms=20)
        if r.status != decoder.NO_PREAMBLE:
            total += r.corrections
            if r.ok:
                assert r.text == "count my corrections"
    assert total > 0                                  # at -15 dB / 20 ms some bits do flip


def test_full_round_trip_hamming_on_and_off():
    for h in (True, False):
        rec = np.concatenate([np.zeros(20000), encode_message("both modes", hamming=h), np.zeros(9000)])
        r = decode_recording(rec, hamming=h)
        assert r.ok and r.text == "both modes" and r.corrections == 0


def test_mismatched_hamming_settings_fail_safely():
    rec = np.concatenate([np.zeros(20000), encode_message("mismatch", hamming=True), np.zeros(9000)])
    r = decode_recording(rec, hamming=False)
    assert r.text is None                             # CRC fail / incomplete, never wrong text
