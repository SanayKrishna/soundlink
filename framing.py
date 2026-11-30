"""Framing: text <-> bytes <-> bits, CRC-16, the preamble chirp and the frame body.

Frame on the air:  [preamble][length (1 B)][payload (N B)][CRC-16 (2 B)]
The "body" is everything after the preamble.  Bit order is MSB-first: the
letter "A" (0x41) becomes 0,1,0,0,0,0,0,1.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import chirp

import config


class FramingError(ValueError):
    """Raised when bits/bytes cannot be turned back into valid data."""


def bytes_to_bits(data: bytes) -> np.ndarray:
    """bytes -> array of 0/1 (uint8), most significant bit first."""
    return np.unpackbits(np.frombuffer(data, dtype=np.uint8))


def bits_to_bytes(bits) -> bytes:
    """Array of 0/1 -> bytes.  The length must be a multiple of 8."""
    bits = np.asarray(bits, dtype=np.uint8)
    if bits.size % 8 != 0:
        raise FramingError(f"bit count {bits.size} is not a multiple of 8")
    if np.any(bits > 1):
        raise FramingError("bits must be 0 or 1")
    return np.packbits(bits).tobytes()


def text_to_bits(text: str) -> np.ndarray:
    """Text -> UTF-8 bytes -> bits."""
    return bytes_to_bits(text.encode("utf-8"))


def bits_to_text(bits) -> str:
    """Bits -> bytes -> text.  Strict: invalid UTF-8 raises FramingError."""
    try:
        return bits_to_bytes(bits).decode("utf-8")
    except UnicodeDecodeError as exc:
        raise FramingError(f"bits are not valid UTF-8: {exc}") from exc


# --- CRC-16 -----------------------------------------------------------------

def crc16_ccitt(data: bytes) -> int:
    """CRC-16/CCITT-FALSE (poly 0x1021, init 0xFFFF).

    The CRC is the remainder of dividing the message (as a huge binary number)
    by the polynomial, using XOR instead of subtraction.  Any burst of up to 16
    flipped bits changes the remainder, so corruption is detected.
    Check value: crc16_ccitt(b"123456789") == 0x29B1.
    """
    crc = config.CRC_INIT
    for byte in data:
        crc ^= byte << 8                       # bring the next byte into the top of the register
        for _ in range(8):
            if crc & 0x8000:
                crc = ((crc << 1) ^ config.CRC_POLY) & 0xFFFF
            else:
                crc = (crc << 1) & 0xFFFF
    return crc


# --- Hamming(7,4) -----------------------------------------------------------
#
# 4 data bits d1..d4 are sent as a 7-bit codeword with 3 parity bits:
#
#     position :  1   2   3   4   5   6   7
#     bit      : p1  p2  d1  p3  d2  d3  d4
#
#     p1 = d1^d2^d4   (checks positions 1,3,5,7)
#     p2 = d1^d3^d4   (checks positions 2,3,6,7)
#     p3 = d2^d3^d4   (checks positions 4,5,6,7)
#
# The receiver recomputes the three checks.  Read as a binary number
# (p3-check, p2-check, p1-check) the result -- the "syndrome" -- is 0 if all is
# well, otherwise it is the POSITION (1..7) of the single flipped bit, which is
# then flipped back.  Two errors in one block cannot be corrected (they get
# wrongly "corrected"); the CRC afterwards catches that damage.

_DATA_POS = [2, 4, 5, 6]               # 0-based indices of d1..d4 inside a codeword


def hamming74_encode(bits) -> np.ndarray:
    """Bits (length multiple of 4) -> Hamming(7,4) codewords (7/4 as long)."""
    arr = np.asarray(bits, dtype=np.uint8)
    if arr.size % 4:
        raise FramingError("Hamming(7,4) needs a multiple of 4 bits")
    d1, d2, d3, d4 = arr.reshape(-1, 4).T
    code = np.stack([d1 ^ d2 ^ d4, d1 ^ d3 ^ d4, d1, d2 ^ d3 ^ d4, d2, d3, d4], axis=1)
    return code.reshape(-1).astype(np.uint8)


def hamming74_decode(bits) -> tuple[np.ndarray, int]:
    """Codeword bits -> (data bits, number of single-bit errors corrected)."""
    arr = np.asarray(bits, dtype=np.uint8)
    if arr.size % 7:
        raise FramingError("Hamming(7,4) needs a multiple of 7 bits")
    c = arr.reshape(-1, 7).copy()
    s1 = c[:, 0] ^ c[:, 2] ^ c[:, 4] ^ c[:, 6]
    s2 = c[:, 1] ^ c[:, 2] ^ c[:, 5] ^ c[:, 6]
    s3 = c[:, 3] ^ c[:, 4] ^ c[:, 5] ^ c[:, 6]
    syndrome = s1 + 2 * s2 + 4 * s3                    # 0 = fine, else error position (1-based)
    bad = np.nonzero(syndrome)[0]
    c[bad, syndrome[bad] - 1] ^= 1                     # flip the offending bit back
    return c[:, _DATA_POS].reshape(-1), int(bad.size)


# --- block interleaver ------------------------------------------------------
#
# A burst of noise (a click, a cough, one strong echo) ruins several ADJACENT
# symbols.  Hamming(7,4) repairs only ONE bad bit per 7-bit block, and adjacent
# bits normally sit in the same block, so a 2-bit burst already defeats it.
#
# The interleaver reorders the coded bits just before they are sent.  Take a
# group of `depth` codewords and write them as rows of a depth x 7 table;
# transmit the table COLUMN by column:
#
#     codewords   A: a0 a1 a2 a3 a4 a5 a6        sent as:  a0 b0 c0 ... g0
#                 B: b0 b1 b2 b3 b4 b5 b6                  a1 b1 c1 ... g1
#                 ...                                      ...
#
# Neighbouring bits on the air now belong to DIFFERENT codewords, so a burst of
# up to `depth` adjacent bad bits puts at most one error in every codeword,
# which Hamming can repair.  The receiver undoes the reordering before decoding.
#
# Group layout: the first group is always exactly `depth` codewords (the
# receiver needs it to read the length byte before it knows the frame size).
# The remaining codewords are cut into groups of `depth`; a leftover shorter
# than `depth` is merged into the last full group.  Only a frame with fewer than
# 2*depth codewords (a payload of 1-3 bytes) ends in a short group that guards
# against shorter bursts only.

def effective_depth(hamming: bool, interleave: int | None = None) -> int:
    """Interleaver depth actually used (0 = none).  Needs Hamming's 7-bit blocks."""
    depth = config.INTERLEAVE_DEPTH if interleave is None else interleave
    return int(depth) if hamming and depth and depth > 1 else 0


def _group_sizes(n_codewords: int, depth: int) -> list[int]:
    """Sizes (in codewords) of the interleaver groups for a stream."""
    if n_codewords <= depth:
        return [n_codewords]
    sizes, rest = [depth], n_codewords - depth
    full, extra = divmod(rest, depth)
    if full == 0:
        return sizes + [rest]
    return sizes + [depth] * (full - 1) + [depth + extra]


def interleave_bits(bits, depth: int) -> np.ndarray:
    """Reorder Hamming codeword bits (length multiple of 7) for transmission."""
    arr = np.asarray(bits, dtype=np.uint8)
    if arr.size % 7:
        raise FramingError("interleaver input must be whole 7-bit codewords")
    if depth <= 1:
        return arr.copy()
    out, pos = [], 0
    for m in _group_sizes(arr.size // 7, depth):
        group = arr[pos:pos + 7 * m].reshape(m, 7)          # rows = codewords
        out.append(group.T.reshape(-1))                     # read column by column
        pos += 7 * m
    return np.concatenate(out) if out else arr.copy()


def deinterleave(bits, depth: int) -> np.ndarray:
    """Exact inverse of interleave()."""
    arr = np.asarray(bits, dtype=np.uint8)
    if arr.size % 7:
        raise FramingError("interleaver input must be whole 7-bit codewords")
    if depth <= 1:
        return arr.copy()
    out, pos = [], 0
    for m in _group_sizes(arr.size // 7, depth):
        group = arr[pos:pos + 7 * m].reshape(7, m)          # rows = columns of the table
        out.append(group.T.reshape(-1))
        pos += 7 * m
    return np.concatenate(out) if out else arr.copy()


# --- preamble ---------------------------------------------------------------

def make_preamble(fs: int | None = None) -> np.ndarray:
    """Linear chirp sweeping PREAMBLE_F_START -> PREAMBLE_F_END over PREAMBLE_MS.

    A chirp is easy to find by cross-correlation: its waveform is unlike
    speech, hum or random noise, and its correlation peak is sharp (about
    1/bandwidth = 0.5 ms wide).  Edges get a raised-cosine fade (no click).
    """
    from encoder import raised_cosine_envelope   # local import: encoder imports framing

    fs = config.SAMPLE_RATE if fs is None else fs
    n = config.ms_to_samples(config.PREAMBLE_MS, fs)
    t = np.arange(n) / fs
    sweep = chirp(t, f0=config.PREAMBLE_F_START, t1=n / fs,
                  f1=config.PREAMBLE_F_END, method="linear")
    return config.AMPLITUDE * sweep * raised_cosine_envelope(n, config.ms_to_samples(config.FADE_MS, fs))


# --- frame body: [length][payload][CRC-16] ----------------------------------

@dataclass
class FrameResult:
    length: int
    payload: bytes
    crc_ok: bool
    crc_received: int
    crc_computed: int


def body_bytes(payload: bytes) -> bytes:
    """[length][payload][CRC-16, big-endian]; the CRC covers length+payload."""
    if len(payload) > config.MAX_PAYLOAD:
        raise FramingError(f"payload is {len(payload)} bytes, max is {config.MAX_PAYLOAD}")
    head = bytes([len(payload)]) + payload
    return head + crc16_ccitt(head).to_bytes(2, "big")


def body_bit_count(payload_len: int, hamming: bool = False, interleave: int = 0) -> int:
    """Number of bits ON THE AIR for the frame body (7/4 as many with Hamming).

    With an interleaver a frame shorter than one group (only an EMPTY payload)
    is padded with all-zero codewords up to `interleave` codewords.
    """
    n = 8 * (config.LENGTH_BYTES + payload_len + 2)
    if not hamming:
        return n
    codewords = n // 4
    if interleave > 1:
        codewords = max(codewords, interleave)
    return 7 * codewords


def build_body_bits(payload: bytes, hamming: bool = False, interleave: int = 0) -> np.ndarray:
    """Body bits to transmit.

    hamming=True: every 4 bits become a 7-bit codeword.
    interleave=D (> 1, needs hamming): the codewords are then interleaved.
    """
    bits = bytes_to_bits(body_bytes(payload))
    if not hamming:
        return bits
    coded = hamming74_encode(bits)
    if interleave > 1:
        short = 7 * interleave - coded.size
        if short > 0:                                      # pad up to one full group
            coded = np.concatenate([coded, np.zeros(short, dtype=np.uint8)])
        coded = interleave_bits(coded, interleave)
    return coded


def parse_body_bits(bits) -> FrameResult:
    """Split body bits into length/payload/CRC and check the CRC.

    `bits` must hold exactly the body (as announced by its own length byte).
    """
    data = bits_to_bytes(bits)
    if len(data) < config.LENGTH_BYTES + 2:
        raise FramingError("body too short")
    length = data[0]
    if len(data) != config.LENGTH_BYTES + length + 2:
        raise FramingError("body size does not match its length byte")
    head, crc_rx = data[:-2], int.from_bytes(data[-2:], "big")
    crc_calc = crc16_ccitt(head)
    return FrameResult(length, data[1:-2], crc_rx == crc_calc, crc_rx, crc_calc)
