"""Check the microphone and speaker before trying to send a message.

    python mictest.py                 # 3 s level check + 2000 Hz tone test
    python mictest.py --list-devices
    python mictest.py --level-only    # skip the tone test (no speaker needed)

Test 1 records 3 s of room sound and shows the volume.
Test 2 plays a 2000 Hz tone for 2 s from the speaker while recording, then
compares the energy at 2000 Hz with the background.  Windows "audio
enhancements" / noise suppression often erase steady tones, which would make
SoundLink fail even though the mic works for speech.
"""
from __future__ import annotations

import argparse
import time

import numpy as np

import audio_io
import config
from audio_io import AudioError
from decoder import goertzel_energy

BAR_WIDTH = 40


def bar(db: float) -> str:
    """Level bar from -60 dBFS (empty) to 0 dBFS (full)."""
    n = int(round(np.clip((db + 60) / 60, 0, 1) * BAR_WIDTH))
    return "[" + "#" * n + "-" * (BAR_WIDTH - n) + "]"


def tone_level_db(x: np.ndarray, freq: float) -> float:
    """Amplitude at `freq` in dBFS (single-bin DFT, Hann windowed, scaled so a
    full-scale sine reads 0 dBFS)."""
    w = np.hanning(len(x))
    mag = np.sqrt(goertzel_energy(x * w, freq)) / (np.sum(w) / 2)
    return audio_io.dbfs(mag)


def level_test(device) -> None:
    print("\n[1/2] Level test: stay quiet for a moment, recording 3 s ...")
    x = audio_io.record(3.0, device)
    r, peak = audio_io.rms(x), float(np.max(np.abs(x))) if x.size else 0.0
    print(f"  RMS  {audio_io.dbfs(r):6.1f} dBFS  {bar(audio_io.dbfs(r))}")
    print(f"  peak {audio_io.dbfs(peak):6.1f} dBFS")
    if x.size == 0 or peak == 0.0:
        print("  PROBLEM: the microphone delivered only silence (muted, or wrong device).")
    elif peak > 0.99:
        print("  WARNING: clipping. Lower the microphone input volume.")
    else:
        print("  Background level looks fine. (Quiet room: about -60 to -45 dBFS.)")


def tone_test(device) -> None:
    print(f"\n[2/2] Tone test: playing {config.MIC_TEST_TONE_HZ} Hz for 2 s from the speaker. "
          "Turn the volume to about 50-70%.")
    fs, f = config.SAMPLE_RATE, config.MIC_TEST_TONE_HZ
    t = np.arange(int(2.0 * fs)) / fs
    tone = 0.5 * np.sin(2 * np.pi * f * t) * np.minimum(1, np.minimum(t, t[-1] - t) / 0.02)

    rec = audio_io.Recorder(device)
    rec.start()
    time.sleep(0.6)                                     # background only
    audio_io.play(tone, blocking=False)
    time.sleep(2.0 + 0.3)
    x = rec.stop()
    audio_io.stop_playback()

    bg = x[int(0.1 * fs):int(0.5 * fs)]                 # before the tone
    sig = x[int(0.9 * fs):int(2.3 * fs)]                # steady middle of the tone
    if len(sig) < fs or len(bg) < 1000:
        print("  Recording too short - could not run the tone test.")
        return
    bg_db, sig_db = tone_level_db(bg, f), tone_level_db(sig, f)
    spec = np.abs(np.fft.rfft(sig * np.hanning(len(sig)), n=1 << 16))
    peak_hz = np.fft.rfftfreq(1 << 16, 1 / fs)[spec.argmax()]
    snr = sig_db - bg_db
    print(f"  background at {f} Hz : {bg_db:6.1f} dBFS")
    print(f"  tone at {f} Hz       : {sig_db:6.1f} dBFS   (strongest frequency heard: {peak_hz:.0f} Hz)")
    print(f"  tone-to-background   : {snr:6.1f} dB   (need > {config.MIC_TONE_MIN_SNR_DB} dB)")
    if snr < config.MIC_TONE_MIN_SNR_DB:
        print("\n  The tone is weak or missing. Possible causes: speaker volume too low,\n"
              "  microphone too far away, or Windows is filtering steady tones.\n"
              "  -> Disable audio enhancements: Settings -> System -> Sound -> [mic] -> "
              "Audio enhancements: Off\n"
              "     (also turn off any Realtek/Dolby/Intel/MaxxAudio noise suppression), then re-run.")
    else:
        print("  PASS: the microphone hears a pure tone clearly.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--list-devices", action="store_true")
    ap.add_argument("--device", default=None, help="input device index or name")
    ap.add_argument("--level-only", action="store_true")
    args = ap.parse_args()
    try:
        if args.list_devices:
            print(audio_io.list_devices())
            return
        dev = args.device
        if dev is not None and dev.isdigit():
            dev = int(dev)
        print("Using input device:", audio_io.default_device("input", dev))
        level_test(dev)
        if not args.level_only:
            tone_test(dev)
    except AudioError as exc:
        print(f"ERROR: {exc}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
