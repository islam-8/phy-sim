"""Received 16-QAM constellation of a massive-MIMO downlink, without and with RZF precoding.

64 base-station antennas serve 8 single-antenna users at 20 dB total transmit SNR over i.i.d.
Rayleigh fading with perfect channel knowledge. Every user only divides by its own effective
gain (scalar equalisation), so what is left of the other users' streams shows up as spread.
Writes results/constellation_before_after.png.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt

import plotstyle as ps
from phy_sim.channel import awgn, snr_db_to_noise_var
from phy_sim.mimo import make_precoder, rayleigh_channel
from phy_sim.modulation import QAMModem

N_TX, N_USERS, M, SNR_DB = 64, 8, 16, 20.0
LIMIT = 1.5  # half-width of the plotted window


def describe_errors(errors: int, bits: int) -> str:
    return f"no bit errors in {bits:,} bits" if errors == 0 else f"BER {errors / bits:.2f}"


def subtitle_line(ax, text: str) -> None:
    """A secondary-colour line between the title and the plot."""
    ax.text(
        0.0,
        1.02,
        text,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=8.5,
        color=ps.TEXT_SECONDARY,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="small sample, for smoke tests")
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=None,
        help="output folder (default: results/, or results/quick/ with --quick)",
    )
    args = parser.parse_args()
    results_dir = args.results_dir or ps.default_results_dir(args.quick)

    rng = np.random.default_rng(2026)
    modem = QAMModem(M)
    n_channels, n_symbols = (4, 25) if args.quick else (40, 100)
    H = rayleigh_channel(N_USERS, N_TX, rng, batch=(n_channels,))
    bits = rng.integers(
        0, 2, size=(n_channels, N_USERS, n_symbols * modem.bits_per_symbol), dtype=np.uint8
    )
    symbols = modem.modulate(bits)
    noise_var = snr_db_to_noise_var(SNR_DB)

    panels = []
    for name, title, color in (
        ("none", "No precoding", ps.REFERENCE),
        ("rzf", "RZF precoding", ps.AQUA),
    ):
        W = make_precoder(name, H, noise_var)
        G = H @ W
        received = awgn(G @ symbols, noise_var, rng)
        equalised = received / np.diagonal(G, axis1=-2, axis2=-1)[..., None]
        errors = int(np.sum(modem.demodulate_hard(equalised) != bits))
        panels.append((title, color, equalised.ravel(), describe_errors(errors, bits.size)))

    ps.apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(11.6, 4.4), constrained_layout=True)
    fig.get_layout_engine().set(rect=(0, 0.08, 1, 0.92))
    ideal = modem.constellation()
    boundary = 2.0 / modem.norm  # decision thresholds sit midway between amplitude levels

    ax = axes[0]
    ax.scatter(ideal.real, ideal.imag, s=26, color=ps.TEXT_PRIMARY, zorder=3)
    for k, point in enumerate(ideal):
        label = format(k, f"0{modem.bits_per_symbol}b")
        ax.annotate(
            label,
            (point.real, point.imag),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center",
            fontsize=7,
            color=ps.TEXT_SECONDARY,
        )
    ax.set_title("Transmitted 16-QAM", pad=18)
    subtitle_line(ax, "Gray labels: neighbours differ in one bit")

    for ax, (title, color, points, summary) in zip(axes[1:], panels, strict=True):
        inside = (np.abs(points.real) <= LIMIT) & (np.abs(points.imag) <= LIMIT)
        ax.scatter(
            points.real[inside],
            points.imag[inside],
            s=4,
            color=color,
            alpha=0.35,
            linewidths=0,
            zorder=2,
        )
        ax.scatter(
            ideal.real,
            ideal.imag,
            s=30,
            facecolor="none",
            edgecolor=ps.TEXT_PRIMARY,
            linewidths=0.9,
            zorder=3,
        )
        outside = 100.0 * (1.0 - inside.mean())
        ax.set_title(title, pad=18)
        if outside >= 1.0:
            summary += f" \u00b7 {outside:.0f}% of points outside the window"
        subtitle_line(ax, summary)

    for ax in axes:
        for edge in (-boundary, 0.0, boundary):  # decision regions of the hard demodulator
            ax.axvline(edge, color=ps.GRID, linewidth=0.8, zorder=1)
            ax.axhline(edge, color=ps.GRID, linewidth=0.8, zorder=1)
        ax.set_xlim(-LIMIT, LIMIT)
        ax.set_ylim(-LIMIT, LIMIT)
        ax.set_aspect("equal")
        ax.set_xlabel("In-phase")
        ax.grid(False)
    axes[0].set_ylabel("Quadrature")

    path = ps.finish(
        fig,
        "constellation_before_after.png",
        results_dir,
        subtitle=(
            f"{N_TX} antennas, {N_USERS} users, {SNR_DB:.0f} dB total transmit SNR, "
            "i.i.d. Rayleigh, perfect CSI, scalar per-user equalisation. No precoding: user k's "
            "stream is sent from antenna k only.\n"
            f"{n_channels * N_USERS * n_symbols:,} received symbols per panel; rings mark the "
            "ideal points."
        ),
    )
    print("wrote", path)


if __name__ == "__main__":
    main()
