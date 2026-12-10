"""Sum rate and BER of MRT, ZF and regularised-ZF precoding in a multi-user massive MIMO downlink.

64 base-station antennas serve 8 single-antenna users over i.i.d. Rayleigh fading with perfect
channel knowledge. Writes results/mimo_downlink.png and results/mimo_downlink.csv.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt

import plotstyle as ps
from phy_sim.simulator import simulate_mimo_downlink

N_TX, N_USERS, M = 64, 8, 16
SNR_DB = list(range(-10, 31, 5))
SERIES = [
    ("mrt", "MRT", ps.BLUE, "o"),
    ("zf", "ZF", ps.ORANGE, "s"),
    ("rzf", "RZF", ps.AQUA, "^"),
]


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

    n_channels, n_symbols = (40, 40) if args.quick else (1000, 250)
    n_bits = n_channels * N_USERS * n_symbols * 4
    results = {}
    for name, _, _, _ in SERIES + [("none", "No precoding", ps.REFERENCE, "s")]:
        print(f"simulating {name} ...", flush=True)
        results[name] = simulate_mimo_downlink(
            name,
            SNR_DB,
            n_tx=N_TX,
            n_users=N_USERS,
            M=M,
            n_channels=n_channels,
            symbols_per_channel=n_symbols,
            seed=2026,
        )

    results_dir.mkdir(parents=True, exist_ok=True)
    with open(results_dir / "mimo_downlink.csv", "w", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["precoder", "snr_db", "ber", "sum_rate_bit_s_hz"])
        for name, r in results.items():
            for snr, ber, rate in zip(r.snr_db, r.ber, r.sum_rate, strict=True):
                writer.writerow([name, f"{snr:g}", f"{ber:.3e}", f"{rate:.3f}"])

    ps.apply_style()
    fig, (ax_rate, ax_ber) = plt.subplots(1, 2, figsize=(10.4, 4.4), constrained_layout=True)
    fig.get_layout_engine().set(rect=(0, 0.08, 1, 0.92))

    for name, label, color, marker in SERIES:
        r = results[name]
        ps.plot_series(ax_rate, r.snr_db, r.sum_rate, color, label, marker=marker)
        keep = r.ber > 0  # a log axis cannot show "no error observed"
        ps.plot_series(ax_ber, r.snr_db[keep], r.ber[keep], color, label, marker=marker)
    none = results["none"]
    ps.plot_series(ax_ber, none.snr_db, none.ber, ps.REFERENCE, "No precoding", marker="s")

    mrt, zf = results["mrt"], results["zf"]
    ps.direct_label(ax_rate, 30, zf.sum_rate[-1], "ZF and RZF", dy=0)
    ps.direct_label(ax_rate, 30, mrt.sum_rate[-1], "MRT", dy=0)
    ps.direct_label(ax_ber, 30, results["mrt"].ber[-1], "MRT", dy=0)
    ps.direct_label(ax_ber, 30, none.ber[-1], "No precoding", dy=0)
    last_zf = int(np.flatnonzero(zf.ber > 0)[-1])
    ps.direct_label(ax_ber, zf.snr_db[last_zf], zf.ber[last_zf], "ZF and RZF", dx=8, dy=8)
    if last_zf + 1 < zf.snr_db.size:  # say why the curve stops instead of leaving a gap
        ax_ber.annotate(
            f"no errors seen from {zf.snr_db[last_zf + 1]:g} dB up",
            (zf.snr_db[last_zf], zf.ber[last_zf]),
            xytext=(8, -7),
            textcoords="offset points",
            va="center",
            fontsize=8,
            color=ps.TEXT_SECONDARY,
        )

    ax_rate.set_title("Sum rate")
    ax_ber.set_title("Bit error rate (16-QAM, uncoded)")
    ax_rate.set_ylabel("bit/s/Hz, 8 users")
    ax_ber.set_ylabel("BER")
    ax_ber.set_yscale("log")
    ax_ber.set_ylim(1e-7, 1)
    for ax in (ax_rate, ax_ber):
        ax.set_xlabel("Total transmit SNR (dB)")
        ax.set_xlim(-10, 41)
    ax_rate.legend(loc="upper left")
    path = ps.finish(
        fig,
        "mimo_downlink.png",
        results_dir,
        subtitle=(
            f"{N_TX} antennas, {N_USERS} single-antenna users, i.i.d. Rayleigh, perfect CSI. "
            "ZF and RZF coincide at this scale (8 users share 64 antennas).\n"
            f"BER over {n_bits:,} bits per point; points with no observed error are not drawn."
        ),
    )
    print("wrote", path)


if __name__ == "__main__":
    main()
