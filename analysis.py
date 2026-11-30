"""Plots: BER curves from the sweep (and, from Stage 5, spectrograms)."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")                      # no GUI needed (also required by the Flask app)
import matplotlib.pyplot as plt

import config

# Validated categorical colours (blue, orange, aqua) on a light chart surface.
SURFACE, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
COLORS = {20: "#2a78d6", 50: "#eb6834", 100: "#1baf7a"}
MARKERS = {20: "o", 50: "s", 100: "^"}     # shape as a second cue (colour is not the only encoding)


def _style(ax) -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _series(rows, symbol_ms, hamming, key, lo, hi):
    pts = sorted((r["snr_db"], r[key]) for r in rows
                 if r["symbol_ms"] == symbol_ms and r["hamming"] == hamming and lo <= r["snr_db"] <= hi)
    return [p[0] for p in pts], [p[1] for p in pts]


def _plot(rows, path, key, ylabel, title, snr_range, symlog) -> None:
    lo, hi = snr_range
    fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=150, facecolor=SURFACE)
    _style(ax)
    hams = sorted({r["hamming"] for r in rows})
    for sym in sorted({r["symbol_ms"] for r in rows}):
        for h in hams:
            x, y = _series(rows, sym, h, key, lo, hi)
            if not x:
                continue
            ax.plot(x, y, color=COLORS[sym], marker=MARKERS[sym], markersize=5, linewidth=2,
                    linestyle="--" if h else "-", markerfacecolor=SURFACE if h else COLORS[sym],
                    markeredgewidth=1.5,
                    label=f"{sym} ms" + (" + Hamming" if len(hams) > 1 and h else
                                         " (no Hamming)" if len(hams) > 1 else ""))
    if symlog:                                     # linear near 0 so a BER of exactly 0 is visible
        ax.set_yscale("symlog", linthresh=1e-3)
        ax.set_ylim(0, 0.6)
        ax.set_yticks([0, 1e-3, 1e-2, 1e-1, 0.5])
        ax.set_yticklabels(["0", "0.001", "0.01", "0.1", "0.5"])
    else:
        ax.set_ylim(-0.03, 1.03)
    ax.set_xlim(hi + 0.5, lo - 0.5)                   # SNR falls left to right: harder to the right
    ax.set_xticks(range(hi, lo - 1, -(2 if hi - lo <= 24 else 4)))
    if key == "ber":
        _annotate_ber(ax, rows, lo, hi)
    ax.set_xlabel("SNR (dB)  -  noisier to the right", color=INK2, fontsize=10)
    ax.set_ylabel(ylabel, color=INK2, fontsize=10)
    ax.set_title(title, loc="left", color=INK, fontsize=11, fontweight="bold")
    leg = ax.legend(frameon=False, fontsize=9, labelcolor=INK2, ncol=2 if len(hams) > 1 else 1)
    for t in leg.get_texts():
        t.set_color(INK2)
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


def _annotate_ber(ax, rows, lo, hi) -> None:
    """Note an all-zero plot, and mark where the real preamble search gives up."""
    inside = [r for r in rows if lo <= r["snr_db"] <= hi]
    if all(r["ber"] == 0 for r in inside):
        ax.text(0.5, 0.3, "No bit errors at any SNR in this range", transform=ax.transAxes,
                ha="center", color=INK2, fontsize=10)
    lost = [r["snr_db"] for r in inside if r["sync_rate"] < 0.5]
    if lost and max(lost) >= lo:
        x = max(lost) + 1
        ax.axvline(x, color=MUTED, linestyle=":", linewidth=1.2)
        ax.text(x + 0.3, 0.6, "preamble not detected\nbeyond this point (CRC fails)",
                transform=ax.get_xaxis_transform(), color=INK2, fontsize=8, ha="right", va="top")


def save_spectrogram(samples, path, fs: int = config.SAMPLE_RATE, start_time: float | None = None,
                     max_hz: int = 4000) -> None:
    """Spectrogram PNG (dark, magma) showing the two FSK tones as two bright rows.

    The same style is used by the web UI.  Time on x, frequency on y, colour =
    energy in dB.  Dashed hairlines mark F0 and F1; a dotted line marks where
    the decoder found the preamble.
    """
    import numpy as np
    from scipy.signal import spectrogram

    bg, grey = "#0B0B0C", "#8A8A8E"
    x = np.asarray(samples, dtype=np.float64)
    fig, ax = plt.subplots(figsize=(8, 3.2), dpi=150, facecolor=bg)
    ax.set_facecolor(bg)
    if len(x) > 2048:
        f, t, sxx = spectrogram(x, fs, nperseg=2048, noverlap=1536, window="hann")
        keep = f <= max_hz
        db = 10 * np.log10(sxx[keep] + 1e-12)
        ax.pcolormesh(t, f[keep], db, cmap="magma", shading="auto",
                      vmin=db.max() - 70, vmax=db.max())
    for hz in (config.F0, config.F1):
        ax.axhline(hz, color="white", alpha=0.35, linewidth=0.6, linestyle=(0, (4, 4)))
        ax.text(1.005, hz / max_hz, f"{hz} Hz", transform=ax.transAxes, color=grey,
                fontsize=7, va="center")
    if start_time is not None:
        ax.axvline(start_time, color="white", alpha=0.6, linewidth=0.8, linestyle=":")
    ax.set_ylim(0, max_hz)
    ax.set_xlabel("time (s)", color=grey, fontsize=8)
    ax.set_ylabel("Hz", color=grey, fontsize=8)
    ax.tick_params(colors=grey, labelsize=7)
    for side in ax.spines.values():
        side.set_color("#2a2a2c")
    fig.tight_layout()
    fig.savefig(path, facecolor=bg)
    plt.close(fig)


def plot_burst(rows, path, depth: int = 7) -> None:
    """CRC pass rate vs burst length for no coding / Hamming / Hamming+interleaver.

    One panel per burst type.  Colours + marker shapes + a legend identify the
    schemes (never colour alone).
    """
    style = {"none": ("#eb6834", "s", "No coding"),
             "hamming": ("#2a78d6", "o", "Hamming(7,4)"),
             "hamming+interleaver": ("#1baf7a", "^", f"Hamming + interleaver (depth {depth})")}
    titles = {"flip": "N consecutive symbols inverted", "noise": "N consecutive symbols hit by loud noise"}
    kinds = [k for k in ("flip", "noise") if any(r["kind"] == k for r in rows)]
    fig, axes = plt.subplots(1, len(kinds), figsize=(5.4 * len(kinds), 4.4), dpi=150,
                             facecolor=SURFACE, sharey=True, squeeze=False)
    for ax, kind in zip(axes[0], kinds):
        _style(ax)
        for scheme, (color, marker, label) in style.items():
            pts = sorted((r["burst_len"], r["crc_pass_rate"] * 100) for r in rows
                         if r["kind"] == kind and r["scheme"] == scheme)
            ax.plot([p[0] for p in pts], [p[1] for p in pts], color=color, marker=marker, markersize=5,
                    linewidth=2, label=label)
        ax.axvline(depth, color=MUTED, linestyle=":", linewidth=1.2)
        ax.text(depth + 0.2, 55, "interleaver\ndepth", color=INK2, fontsize=8, va="center")
        ax.set_ylim(-3, 103)
        ax.set_xlabel("Burst length N (symbols)", color=INK2, fontsize=10)
        ax.set_title(titles[kind], loc="left", color=INK, fontsize=10, fontweight="bold")
    axes[0][0].set_ylabel("Messages received intact (CRC pass, %)", color=INK2, fontsize=10)
    handles, labels = axes[0][0].get_legend_handles_labels()
    leg = fig.legend(handles, labels, frameon=False, fontsize=9, loc="lower center", ncol=len(labels))
    for t in leg.get_texts():
        t.set_color(INK2)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


def plot_ber(rows, path, snr_range=(0, 20)) -> None:
    """BER vs SNR, one line per symbol duration (dashed = with Hamming)."""
    _plot(rows, path, "ber", "Bit error rate (symlog scale)",
          "Bit error rate vs SNR", snr_range, symlog=True)


def plot_crc(rows, path, snr_range=(-24, 20)) -> None:
    """Fraction of messages whose CRC passed and text was exact."""
    _plot(rows, path, "crc_pass_rate", "Messages received intact",
          "CRC pass rate vs SNR", snr_range, symlog=False)
