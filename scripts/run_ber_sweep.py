"""BER and BLER of uncoded, Polar (SC) and LDPC (min-sum) QPSK over AWGN.

Writes results/ber_coded_awgn.png and results/ber_coded_awgn.csv.
Use --quick for a fast smoke run (few blocks, written to --results-dir).
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt

import plotstyle as ps
from phy_sim.simulator import simulate_coded_link

N, K = 256, 128
EBN0_DB = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0]
SERIES = [
    ("uncoded", "Uncoded QPSK", ps.REFERENCE, "s"),
    ("polar", "Polar SC (256,128)", ps.BLUE, "o"),
    ("ldpc", "LDPC min-sum (256,128)", ps.ORANGE, "^"),
]
LABEL_OFFSET = {"uncoded": (6, 10, "left"), "polar": (8, 0, "left"), "ldpc": (-9, 0, "right")}
HOLLOW_BELOW = 100  # fewer observed error events than this: wide confidence interval
OMIT_BELOW = 10  # fewer than this: too few events to plot a rate


def q_function(x: float) -> float:
    return 0.5 * math.erfc(x / math.sqrt(2.0))


def events(scheme: str, point) -> int:
    """Error events that limit a point's accuracy (failed blocks for coded links)."""
    return point.bit_errors if scheme == "uncoded" else point.block_errors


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

    if args.quick:
        max_blocks, min_bit_errors, min_block_errors = 400, 50, 10
    else:
        max_blocks, min_bit_errors, min_block_errors = 60_000, 500, 100
    ebn0 = EBN0_DB[::2] if args.quick else EBN0_DB

    results = {}
    for scheme, label, _, _ in SERIES:
        print(f"simulating {label} ...", flush=True)
        results[scheme] = simulate_coded_link(
            scheme,
            ebn0,
            M=4,
            N=N,
            K=K,
            max_blocks=max_blocks,
            min_bit_errors=min_bit_errors,
            min_block_errors=min_block_errors,
            seed=2026,
        )

    results_dir.mkdir(parents=True, exist_ok=True)
    with open(results_dir / "ber_coded_awgn.csv", "w", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(
            [
                "scheme",
                "ebn0_db",
                "ber",
                "bler",
                "info_bits",
                "bit_errors",
                "blocks",
                "block_errors",
            ]
        )
        for scheme, points in results.items():
            for p in points:
                writer.writerow(
                    [
                        scheme,
                        p.ebn0_db,
                        f"{p.ber:.3e}",
                        f"{p.bler:.3e}",
                        p.bits,
                        p.bit_errors,
                        p.blocks,
                        p.block_errors,
                    ]
                )

    ps.apply_style()
    fig, (ax_ber, ax_bler) = plt.subplots(1, 2, figsize=(10.4, 4.6), constrained_layout=True)
    fig.get_layout_engine().set(rect=(0, 0.08, 1, 0.92))
    theory_x = np.linspace(0, 5, 101)
    theory = [q_function(math.sqrt(2 * 10 ** (x / 10))) for x in theory_x]
    ax_ber.plot(
        theory_x, theory, color=ps.REFERENCE, linestyle=(0, (4, 3)), linewidth=1.2, zorder=2
    )

    for scheme, label, color, marker in SERIES:
        for ax, field in ((ax_ber, "ber"), (ax_bler, "bler")):
            if scheme == "uncoded" and field == "bler":
                continue  # a block of uncoded bits is not a codeword; BLER is only meaningful coded
            shown = [p for p in results[scheme] if events(scheme, p) >= OMIT_BELOW]
            xs = [p.ebn0_db for p in shown]
            ys = [getattr(p, field) for p in shown]
            hollow = [events(scheme, p) < HOLLOW_BELOW for p in shown]
            ps.plot_series(ax, xs, ys, color, label, marker=marker, hollow=hollow)
            dx, dy, ha = LABEL_OFFSET[scheme]
            ps.direct_label(ax, xs[-1], ys[-1], label.split(" (")[0], dx=dx, dy=dy, ha=ha)

    ax_ber.annotate(
        "theory: Q(√(2Eb/N0))",
        (3.2, q_function(math.sqrt(2 * 10 ** (3.2 / 10)))),
        xytext=(8, 6),
        textcoords="offset points",
        fontsize=8,
        color=ps.TEXT_SECONDARY,
    )
    ax_ber.set_title("Bit error rate")
    ax_bler.set_title("Block error rate")
    for ax in (ax_ber, ax_bler):
        ax.set_yscale("log")
        ax.set_xlim(0, 6.5)
        ax.set_xlabel("Eb/N0 per information bit (dB)")
    ax_ber.set_ylim(1e-6, 1)
    ax_bler.set_ylim(1e-4, 1)
    ax_ber.set_ylabel("BER")
    ax_bler.set_ylabel("BLER (256-bit block)")
    ax_ber.legend(loc="lower left")
    handles, labels = ax_bler.get_legend_handles_labels()
    ax_bler.legend(handles, labels, loc="lower left")
    path = ps.finish(
        fig,
        "ber_coded_awgn.png",
        results_dir,
        subtitle=(
            "QPSK, AWGN, rate 1/2, N=256. Plain SC polar decoding (no CRC or list) and "
            "50-iteration normalised min-sum LDPC.\n"
            f"Each point runs until {min_block_errors} failed blocks ({min_bit_errors} bit errors "
            f"for uncoded) or {max_blocks:,} blocks. Hollow marker: fewer than {HOLLOW_BELOW} "
            f"error events. Fewer than {OMIT_BELOW}: not drawn."
        ),
    )
    print("wrote", path)


if __name__ == "__main__":
    main()
