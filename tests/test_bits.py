import numpy as np
import pytest

from framing import (FramingError, bits_to_bytes, bits_to_text, bytes_to_bits,
                     text_to_bits)


def test_known_vector_letter_A():
    assert text_to_bits("A").tolist() == [0, 1, 0, 0, 0, 0, 0, 1]


def test_msb_first_two_bytes():
    assert bytes_to_bits(b"\x80\x01").tolist() == [1, 0, 0, 0, 0, 0, 0, 0,
                                                    0, 0, 0, 0, 0, 0, 0, 1]


@pytest.mark.parametrize("text", ["", "a", "Hello SoundLink", "héllo ✓", "日本語", "x" * 200])
def test_text_round_trip(text):
    assert bits_to_text(text_to_bits(text)) == text


def test_bits_are_zero_or_one_uint8():
    bits = text_to_bits("hi there")
    assert bits.dtype == np.uint8 and set(bits.tolist()) <= {0, 1}
    assert bits.size == 8 * len("hi there")


def test_utf8_multibyte_length():
    assert text_to_bits("✓").size == 24          # 3 bytes in UTF-8


def test_bits_to_bytes_rejects_partial_byte():
    with pytest.raises(FramingError):
        bits_to_bytes([1, 0, 1])


def test_bits_to_bytes_rejects_non_bits():
    with pytest.raises(FramingError):
        bits_to_bytes([2, 0, 0, 0, 0, 0, 0, 0])


def test_invalid_utf8_raises():
    with pytest.raises(FramingError):
        bits_to_text(bytes_to_bits(b"\xff\xfe"))
