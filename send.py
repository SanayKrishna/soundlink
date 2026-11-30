"""Send a text message through the speaker.

    python send.py "Hello"

Start receive.py (or press Listen in the web page) on the OTHER laptop first.
"""
from __future__ import annotations

import argparse

import audio_io
import config
from audio_io import AudioError
from encoder import encode_message, frame_duration_s


def main() -> None:
    ap = argparse.ArgumentParser(description="Play a SoundLink message through the speaker.")
    ap.add_argument("text")
    ap.add_argument("--device", default=None, help="output device index or name")
    ap.add_argument("--no-hamming", action="store_true", help="receiver must be configured the same way")
    args = ap.parse_args()

    payload = args.text.encode("utf-8")
    if len(payload) > config.MAX_PAYLOAD:
        raise SystemExit(f"Message is {len(payload)} bytes; maximum is {config.MAX_PAYLOAD}.")
    hamming = False if args.no_hamming else None
    samples = encode_message(args.text, hamming=hamming, pad_silence=True)
    dur = frame_duration_s(len(payload), pad_silence=True, hamming=hamming)
    dev = int(args.device) if args.device and args.device.isdigit() else args.device
    print(f"Sending {len(payload)} bytes ({dur:.1f} s of audio). Make sure the receiver is listening.")
    try:
        audio_io.play(samples, dev)
    except AudioError as exc:
        raise SystemExit(f"ERROR: {exc}")
    print("Done.")


if __name__ == "__main__":
    main()
