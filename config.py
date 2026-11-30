"""SoundLink protocol settings -- the ONLY place these values are defined.

Sender and receiver both import from this file, so BOTH LAPTOPS MUST HAVE AN
IDENTICAL config.py.  If one value differs (a frequency, the symbol length,
Hamming on/off ...) the receiver will decode garbage or find no preamble.

Frame on the air:

    [ preamble chirp ][ length (1 B) ][ payload (N B) ][ CRC-16 (2 B) ]
      1000->3000 Hz      N = 0..255      UTF-8 text       over length+payload
      300 ms

After the preamble every bit is sent as one "slot": a tone of SYMBOL_MS
(bit 0 -> F0, bit 1 -> F1) followed by GUARD_MS of silence.
"""

# --- audio format -----------------------------------------------------------
SAMPLE_RATE = 44100          # Hz, mono, 16-bit PCM
AMPLITUDE = 0.8              # peak level of generated audio (1.0 = full scale)

# --- binary FSK -------------------------------------------------------------
F0 = 1800                    # Hz, tone that means bit 0
F1 = 2400                    # Hz, tone that means bit 1
SYMBOL_MS = 50               # duration of one tone
GUARD_MS = 10                # silent gap after every tone (limits echo smearing)
FADE_MS = 5                  # raised-cosine fade-in / fade-out on every tone
ANALYSIS_FRACTION = 0.7      # decoder looks only at the central 70% of each tone

# --- preamble (linear chirp, found by cross-correlation) --------------------
PREAMBLE_F_START = 1000      # Hz
PREAMBLE_F_END = 3000        # Hz
PREAMBLE_MS = 300
PREAMBLE_THRESHOLD = 0.25    # min normalised correlation (0..1) to accept a preamble

# --- frame format -----------------------------------------------------------
LENGTH_BYTES = 1             # payload length field
MAX_PAYLOAD = 255            # bytes (what fits in the length field)
CRC_POLY = 0x1021            # CRC-16/CCITT-FALSE
CRC_INIT = 0xFFFF
USE_HAMMING = True           # Hamming(7,4) on length+payload+CRC (both ends must agree)
INTERLEAVE_DEPTH = 7         # block interleaver, in Hamming codewords per group; 0 = off
                             # (only used together with Hamming; both ends must agree)

# --- live audio -------------------------------------------------------------
LEAD_SILENCE_MS = 500        # silence played before the preamble (lets the speaker wake up)
TAIL_SILENCE_MS = 500        # silence played after the last symbol
RECORD_SECONDS = 15          # default recording length for receive.py / the UI
MIC_TEST_TONE_HZ = 2000      # tone used by mictest.py
MIC_TONE_MIN_SNR_DB = 10     # below this, mictest warns about audio enhancements


def ms_to_samples(ms: float, fs: int = SAMPLE_RATE) -> int:
    """Convert milliseconds to a whole number of samples."""
    return int(round(ms * fs / 1000.0))
