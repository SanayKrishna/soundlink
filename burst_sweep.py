"""Burst / echo experiment: does the interleaver rescue Hamming from burst errors?

    python burst_sweep.py                 # burst lengths 0..14, 3 coding schemes, 2 burst types
    python burst_sweep.py --trials 60

Every trial sends a random 20-character message through the simulated channel
(20 dB white noise, random delay and volume, plus one echo of 20-80 ms at -10 dB)
after ONE burst of N consecutive damaged symbols at a random position, and
checks whether the real receiver returns the exact text (CRC pass).

Schemes: "none" (no coding), "hamming" (Hamming(7,4)),
         "hamming+interleaver" (Hamming + block interleaver, depth = config.INTERLEAVE_DEPTH).
Burst types: "flip"  - N consecutive symbols arrive inverted (worst case);
             "noise" - N consecutive symbols are hit by loud in-band noise.
"""
from __future__ import annotations

import argparse
import csv
import string
from pathlib import Path

import numpy as np

import config
from channel_sim import apply_burst, apply_channel
from decoder import decode_recording
from encoder import encode_message
from framing import build_body_bits, effective_depth

OUT = Path(__file__).parent / "outputs"
ECHO = (20, 80, -10)                     # (min delay ms, max delay ms, gain dB)
TEXT_LEN = 20
SCHEMES = {
    "none": dict(hamming=False, interleave=0),
    "hamming": dict(hamming=True, interleave=0),
    "hamming+interleaver": dict(hamming=True, interleave=config.INTERLEAVE_DEPTH),
}


def run_trial(text, scheme, burst_len, kind, snr_db, echo, rng) -> tuple[bool, int]:
    """Return (message received intact, Hamming corrections made)."""
    h, i = SCHEMES[scheme]["hamming"], SCHEMES[scheme]["interleave"]
    frame = encode_message(text, hamming=h, interleave=i)
    sent_bits = build_body_bits(text.encode("utf-8"), h, effective_depth(h, i))
    damaged, _ = apply_burst(frame, sent_bits, rng, burst_len, kind)
    rec, _ = apply_channel(damaged, snr_db, rng, echo=echo)
    res = decode_recording(rec, hamming=h, interleave=i)
    return bool(res.ok and res.text == text), res.corrections


def run_burst_sweep(burst_lens=range(0, 15), kinds=("flip", "noise"), trials=40, snr_db=20,
                    echo=ECHO, seed=0) -> list[dict]:
    alphabet = list(string.ascii_letters + string.digits + " .,!?")
    rows = []
    for kind in kinds:
        for n in burst_lens:
            for k, scheme in enumerate(SCHEMES):
                # same messages, bursts and noise for every scheme (paired comparison)
                rng = np.random.default_rng([seed, 1 if kind == "flip" else 2, n])
                ok, fixed = 0, 0
                for _ in range(trials):
                    text = "".join(rng.choice(alphabet, TEXT_LEN))
                    passed, c = run_trial(text, scheme, n, kind, snr_db, echo, rng)
                    ok += passed
                    fixed += c
                rows.append(dict(kind=kind, burst_len=n, scheme=scheme, trials=trials,
                                 crc_pass_rate=ok / trials, mean_corrections=fixed / trials))
    return rows


def run_echo_sweep(gains_db=(-10, -6, -3, 0), trials=40, snr_db=20, seed=0) -> list[dict]:
    """No burst; echo only, at a fixed 60 ms delay and increasing strength."""
    alphabet = list(string.ascii_letters + string.digits + " .,!?")
    rows = []
    for g in gains_db:
        for scheme in SCHEMES:
            rng = np.random.default_rng([seed, 3, int(g) + 50])
            ok = 0
            for _ in range(trials):
                text = "".join(rng.choice(alphabet, TEXT_LEN))
                ok += run_trial(text, scheme, 0, "flip", snr_db, (60, 60, g), rng)[0]
            rows.append(dict(echo_gain_db=g, scheme=scheme, trials=trials, crc_pass_rate=ok / trials))
    return rows


def save_csv(rows, path) -> None:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--trials", type=int, default=40)
    ap.add_argument("--max-burst", type=int, default=14)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    import analysis
    OUT.mkdir(exist_ok=True)
    print(f"burst sweep: 0..{args.max_burst} symbols x 3 schemes x 2 burst types x {args.trials} trials", flush=True)
    rows = run_burst_sweep(range(0, args.max_burst + 1), trials=args.trials, seed=args.seed)
    save_csv(rows, OUT / "burst_results.csv")
    analysis.plot_burst(rows, OUT / "burst_comparison.png", depth=config.INTERLEAVE_DEPTH)

    print("echo only (60 ms delay), CRC pass rate:", flush=True)
    echo_rows = run_echo_sweep(trials=args.trials, seed=args.seed)
    save_csv(echo_rows, OUT / "echo_results.csv")
    for g in sorted({r["echo_gain_db"] for r in echo_rows}, reverse=True):
        cells = {r["scheme"]: r["crc_pass_rate"] for r in echo_rows if r["echo_gain_db"] == g}
        print(f"  echo {g:>4} dB  " + "  ".join(f"{k}: {v:.2f}" for k, v in cells.items()))

    print("\nCRC pass rate vs burst length (flip bursts):")
    for n in range(0, args.max_burst + 1):
        cells = {r["scheme"]: r["crc_pass_rate"] for r in rows if r["kind"] == "flip" and r["burst_len"] == n}
        print(f"  N={n:>2}  " + "  ".join(f"{k}: {v:.2f}" for k, v in cells.items()))
    print("\nCRC pass rate vs burst length (noise bursts):")
    for n in range(0, args.max_burst + 1):
        cells = {r["scheme"]: r["crc_pass_rate"] for r in rows if r["kind"] == "noise" and r["burst_len"] == n}
        print(f"  N={n:>2}  " + "  ".join(f"{k}: {v:.2f}" for k, v in cells.items()))


if __name__ == "__main__":
    main()
