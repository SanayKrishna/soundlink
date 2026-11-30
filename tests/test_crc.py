import numpy as np
import pytest

import config
from framing import (FramingError, body_bit_count, body_bytes, build_body_bits,
                     bytes_to_bits, crc16_ccitt, parse_body_bits)


def test_crc_standard_check_value():
    assert crc16_ccitt(b"123456789") == 0x29B1       # published CRC-16/CCITT-FALSE check value


def test_crc_empty_is_init_value():
    assert crc16_ccitt(b"") == config.CRC_INIT


def test_every_single_bit_flip_is_detected():
    data = b"SoundLink"
    good = crc16_ccitt(data)
    for i in range(len(data) * 8):
        flipped = bytearray(data)
        flipped[i // 8] ^= 1 << (i % 8)
        assert crc16_ccitt(bytes(flipped)) != good


def test_body_layout():
    body = body_bytes(b"Hi")
    assert body[0] == 2 and body[1:3] == b"Hi" and len(body) == 1 + 2 + 2
    assert len(build_body_bits(b"Hi")) == body_bit_count(2) == 40


def test_parse_body_round_trip():
    fr = parse_body_bits(build_body_bits("héllo".encode()))
    assert fr.crc_ok and fr.payload == "héllo".encode() and fr.length == 6


def test_parse_detects_corruption():
    bits = build_body_bits(b"payload").copy()
    bits[20] ^= 1
    assert not parse_body_bits(bits).crc_ok


def test_payload_too_long():
    with pytest.raises(FramingError):
        body_bytes(b"x" * (config.MAX_PAYLOAD + 1))
    assert len(body_bytes(b"x" * config.MAX_PAYLOAD)) == config.MAX_PAYLOAD + 3


def test_empty_payload_ok():
    assert parse_body_bits(build_body_bits(b"")).crc_ok
