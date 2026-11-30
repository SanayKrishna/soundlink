"""Receive a SoundLink message.

    python receive.py                      # listen on the microphone (press this FIRST)
    python receive.py --seconds 30         # allow up to 30 s
    python receive.py --file message.wav   # decode a WAV file instead (single-laptop test)

Live mode stops as soon as a complete frame has been heard (or after
--seconds).  It saves outputs/received.wav and outputs/spectrogram.png.

Phone test: play message.wav from a phone near the laptop mic while this runs
in live mode -- or record the phone playback to a WAV and use --file.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import audio_io
import config
import decoder
from analysis import save_spectrogram
from audio_io import AudioError

OUT = Path(__file__).parent / "outputs"


MAX_WAIT_S = 120.0       # hard cap even if a (corrupted) length byte announces a huge frame


def listen(seconds: float, device=None, hamming=None, until_done: bool = True, on_tick=None,
           should_stop=None):
    """Record from the mic, trying to decode as audio arrives.

    Returns (samples, DecodeResult).  Stops early once a whole frame is in.
    If a preamble is heard, the recording is extended until the announced end
    of the frame (a long message takes longer than `seconds`).
    on_tick(recorder, preamble_found) is called ~20x per second (used by the UI);
    should_stop() -> True aborts the recording.
    """
    rec = audio_io.Recorder(device)
    rec.start()
    found, last_check, result = False, 0.0, None
    deadline = seconds
    try:
        while rec.elapsed < min(deadline, MAX_WAIT_S):
            if should_stop and should_stop():
                break
            time.sleep(0.05)
            now = rec.elapsed
            if now - last_check >= 0.5 and now > config.PREAMBLE_MS / 1000:
                last_check = now
                result = decoder.decode_recording(rec.samples(), hamming=hamming)
                found = result.status != decoder.NO_PREAMBLE
                if result.status == decoder.INCOMPLETE and result.duration_s:
                    deadline = max(seconds, result.start_time_s + result.duration_s + 1.5)
                if until_done and result.status in (decoder.OK, decoder.CRC_FAIL, decoder.BAD_TEXT):
                    break                                   # whole frame received
            if on_tick:
                on_tick(rec, found)
    finally:
        x = rec.stop()
    return x, decoder.decode_recording(x, hamming=hamming)


def main() -> None:
    decoder.utf8_stdout()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--seconds", type=float, default=config.RECORD_SECONDS, help="max recording length")
    ap.add_argument("--full", action="store_true", help="always record the full --seconds")
    ap.add_argument("--file", help="decode this WAV instead of using the microphone")
    ap.add_argument("--device", default=None, help="input device index or name")
    ap.add_argument("--no-hamming", action="store_true", help="must match the sender")
    args = ap.parse_args()
    hamming = False if args.no_hamming else None
    OUT.mkdir(exist_ok=True)

    if args.file:
        x, fs = audio_io.read_wav(args.file)
        if fs != config.SAMPLE_RATE:
            print(f"Note: {args.file} is {fs} Hz; resampled to {config.SAMPLE_RATE} Hz.")
        print(f"Decoding {args.file} ({len(x) / config.SAMPLE_RATE:.1f} s)")
    else:
        dev = int(args.device) if args.device and args.device.isdigit() else args.device
        print(f"Listening for up to {args.seconds:.0f} s ... press Send on the other laptop now.")
        try:
            x, _ = listen(args.seconds, dev, hamming, until_done=not args.full)
        except AudioError as exc:
            raise SystemExit(f"ERROR: {exc}")
        audio_io.write_wav(OUT / "received.wav", x)
        print(f"Saved {OUT / 'received.wav'} ({len(x) / config.SAMPLE_RATE:.1f} s, "
              f"peak {audio_io.dbfs(float((abs(x).max() if len(x) else 0))):.1f} dBFS)")

    res = decoder.decode_recording(x, hamming=hamming)
    save_spectrogram(x, OUT / "spectrogram.png", start_time=res.start_time_s)
    print("\n" + res.report())
    if res.status == decoder.NO_PREAMBLE:
        print("Hints: start Listen BEFORE Send, raise the sender volume, move the laptops closer, "
              "and run mictest.py.")
    print(f"Spectrogram: {OUT / 'spectrogram.png'}")


if __name__ == "__main__":
    main()
