"""Stage 3/4 experiment: BER and CRC pass rate vs SNR and symbol duration.

    python sweep.py                 # one run with the config default for Hamming
    python sweep.py --hamming both  # Stage 4: with and without Hamming(7,4)

Each trial: random text -> encode -> simulated channel -> decode.  Three numbers:

  ber           fraction of wrong bits in the decoded frame body (length+payload+CRC),
                with the frame start taken from the simulator ("oracle timing").
                This isolates the FSK demodulator (+ Hamming) from synchronisation.
  sync_rate     fraction of trials where the REAL preamble search found the frame.
  crc_pass_rate fraction of trials where the full real pipeline returned the exact text.
"""
from __future__ import annotations

import argparse
import csv
import string
from pathlib import Path

import numpy as np

import config
import decoder
from channel_sim import apply_channel
from decoder import decode_recording
from encoder import encode_message, frame_duration_s
from framing import build_body_bits, make_preamble

OUT = Path(__file__).parent / "outputs"
SYMBOLS_MS = (20, 50, 100)
TEXT_LEN = 20                      # characters per trial message


def run_trial(text: str, snr_db: float, symbol_ms: float, rng, hamming=False) -> dict:
    cfg = dict(symbol_ms=symbol_ms)
    frame = encode_message(text, hamming=hamming, interleave=0, **cfg)   # Stage 3/4 compare plain Hamming
    recording, true_start = apply_channel(frame, snr_db, rng)

    # full real pipeline (preamble search + CRC)
    res = decode_recording(recording, hamming=hamming, interleave=0, **cfg)
    synced = res.status not in (decoder.NO_PREAMBLE,) and abs(res.start_time_s * config.SAMPLE_RATE - true_start) < 50

    # bit errors with known timing
    payload = text.encode("utf-8")
    truth = build_body_bits(payload)
    body_start = true_start + len(make_preamble())
    bits, _ = decoder.read_body_bits(recording, body_start, len(payload), hamming, 0, **cfg)
    ber = float(np.mean(bits != truth))
    return dict(ber=ber, crc_ok=res.ok and res.text == text, synced=synced)


def run_sweep(symbol_ms_list=SYMBOLS_MS, snr_list=range(20, -26, -2), trials=30,
              seed=0, hamming=False) -> list[dict]:
    """Return one row per (symbol_ms, snr_db) with averaged results."""
    rows = []
    alphabet = list(string.ascii_letters + string.digits + " .,!?")
    for sym in symbol_ms_list:
        for snr in snr_list:
            rng = np.random.default_rng([seed, int(sym), int(snr) + 100])   # reproducible per cell
            res = []
            for _ in range(trials):
                text = "".join(rng.choice(alphabet, TEXT_LEN))
                res.append(run_trial(text, snr, sym, rng, hamming))
            rows.append(dict(
                hamming=int(hamming), symbol_ms=sym, snr_db=snr, trials=trials,
                ber=float(np.mean([r["ber"] for r in res])),
                crc_pass_rate=float(np.mean([r["crc_ok"] for r in res])),
                sync_rate=float(np.mean([r["synced"] for r in res]))))
    return rows


def throughput_rows(payload_len: int = TEXT_LEN) -> list[dict]:
    """Cost of Hamming: airtime and effective bitrate for a typical message."""
    rows = []
    for sym in SYMBOLS_MS:
        for h in (False, True):
            t = frame_duration_s(payload_len, symbol_ms=sym, hamming=h)
            slot = (sym + config.GUARD_MS) / 1000
            rows.append(dict(symbol_ms=sym, hamming=int(h), payload_bytes=payload_len,
                             channel_bps=round(1 / slot, 1), airtime_s=round(t, 2),
                             effective_bps=round(8 * payload_len / t, 1)))
    return rows


def save_csv(rows, path) -> None:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--trials", type=int, default=30)
    ap.add_argument("--snr-min", type=int, default=-24, help="lowest SNR (dB); default -24")
    ap.add_argument("--step", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hamming", choices=["off", "on", "both"], default="off")
    args = ap.parse_args()

    import analysis                                  # matplotlib only needed here
    OUT.mkdir(exist_ok=True)
    snrs = list(range(20, args.snr_min - 1, -args.step))
    rows = []
    for h in {"off": [False], "on": [True], "both": [False, True]}[args.hamming]:
        print(f"sweep: hamming={h}, {len(snrs)} SNR points x {len(SYMBOLS_MS)} durations x {args.trials} trials")
        rows += run_sweep(SYMBOLS_MS, snrs, args.trials, args.seed, hamming=h)
    save_csv(rows, OUT / "sweep_results.csv")
    tag = "_hamming" if args.hamming == "both" else ("_hamming_only" if args.hamming == "on" else "")
    if args.hamming == "off":
        analysis.plot_ber(rows, OUT / "ber_curve.png", snr_range=(0, 20))
    analysis.plot_ber(rows, OUT / ("ber_hamming.png" if args.hamming == "both" else f"ber_curve_extended{tag}.png"), snr_range=(args.snr_min, 20))
    analysis.plot_crc(rows, OUT / f"crc_pass_rate{tag}.png", snr_range=(args.snr_min, 20))
    if args.hamming == "both":
        tp = throughput_rows()
        save_csv(tp, OUT / "throughput.csv")
        print("throughput cost of Hamming (20-char message):")
        for r in tp:
            print(f"  {r['symbol_ms']:>3} ms  hamming={r['hamming']}  {r['channel_bps']:>5} bit/s on air  "
                  f"{r['airtime_s']:>5} s  -> {r['effective_bps']:>5} payload bps")
    print("wrote", OUT / "sweep_results.csv", "and PNGs in", OUT)
    for r in rows:
        if r["snr_db"] in (20, 0, -10, -16, -20):
            print(f"  ham={r['hamming']} {r['symbol_ms']:>3} ms  SNR {r['snr_db']:>4} dB  "
                  f"BER {r['ber']:.4f}  CRC pass {r['crc_pass_rate']:.2f}")


if __name__ == "__main__":
    main()
