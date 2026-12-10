"""Radiation pattern of a half-wavelength uniform linear array with matched-filter weights.

Left: arrays of 16, 64 and 256 elements steered to 20 degrees (more elements, narrower beam),
zoomed on the main lobe. Right: a 64-element array steered to -45, 0 and +30 degrees over the
whole -90..90 degree range (the beam widens off broadside).
Writes results/beam_pattern.png.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt

import plotstyle as ps
from phy_sim.mimo import array_factor, beamforming_weights, half_power_beamwidth_deg

FLOOR_DB = -45.0
CEIL_DB = 14.0  # headroom above the 0 dB peaks for legends and labels
FIRST_SIDELOBE_DB = -13.3  # sinc-like pattern of uniform weights, large-N limit
MINUS = "−"


def pattern_db(n_antennas: int, steer_deg: float, angles: np.ndarray) -> np.ndarray:
    gain = array_factor(beamforming_weights(n_antennas, steer_deg), angles)
    return np.maximum(10.0 * np.log10(np.maximum(gain, 1e-12)), FLOOR_DB)


def signed(angle: float) -> str:
    text = "0" if angle == 0 else f"{angle:+.0f}"
    return text.replace("-", MINUS) + "°"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="coarser angle grid, for smoke tests")
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=None,
        help="output folder (default: results/, or results/quick/ with --quick)",
    )
    args = parser.parse_args()
    results_dir = args.results_dir or ps.default_results_dir(args.quick)

    fine = 1 if args.quick else 8  # angle-grid refinement; sidelobes of N=256 are ~0.4 deg wide
    zoom = np.linspace(0.0, 40.0, 500 * fine + 1)
    full = np.linspace(-90.0, 90.0, 1800 * fine + 1)

    ps.apply_style()
    fig = plt.figure(figsize=(11.2, 5.6), constrained_layout=True)
    fig.get_layout_engine().set(rect=(0, 0.06, 1, 0.94))
    grid = fig.add_gridspec(3, 2, width_ratios=[1.2, 1.0])
    ax_size = fig.add_subplot(grid[:, 0])
    facets = []
    for row in range(3):
        facets.append(fig.add_subplot(grid[row, 1], sharex=facets[0] if facets else None))

    steer = 20.0
    for n_antennas, color in ((16, ps.BLUE), (64, ps.ORANGE), (256, ps.AQUA)):
        width = half_power_beamwidth_deg(n_antennas, steer)
        ps.plot_series(
            ax_size,
            zoom,
            pattern_db(n_antennas, steer, zoom),
            color,
            f"N = {n_antennas}  (HPBW {width:.1f}°)",
            marker="None",
            linewidth=1.3,
        )
    ax_size.axhline(
        FIRST_SIDELOBE_DB,
        color=ps.REFERENCE,
        linewidth=1.0,
        linestyle=(0, (4, 3)),
        zorder=2,
        label=f"first sidelobe, uniform weights ({FIRST_SIDELOBE_DB:.1f} dB)".replace("-", MINUS),
    )
    ax_size.set_title("Array size, steered to +20° (zoom on the main lobe)")
    ax_size.set_xlim(0, 40)
    ax_size.set_ylim(FLOOR_DB, CEIL_DB)
    ax_size.set_yticks([0, -10, -20, -30, -40])  # relative power never exceeds 0 dB
    ax_size.set_yticklabels(["0"] + [f"{MINUS}{v}" for v in (10, 20, 30, 40)])
    ax_size.set_xlabel("Angle from broadside (degrees)")
    ax_size.set_ylabel("Relative power (dB)")
    ax_size.legend(loc="upper left")

    for ax, steer_deg in zip(facets, (-45.0, 0.0, 30.0), strict=True):
        width = half_power_beamwidth_deg(64, steer_deg)
        ps.plot_series(
            ax, full, pattern_db(64, steer_deg, full), ps.ORANGE, None, marker="None", linewidth=0.9
        )
        ax.axhline(
            FIRST_SIDELOBE_DB, color=ps.REFERENCE, linewidth=0.8, linestyle=(0, (4, 3)), zorder=2
        )
        ax.text(
            0.012,
            0.97,
            f"steered to {signed(steer_deg)}  ·  HPBW {width:.1f}°",
            transform=ax.transAxes,
            va="top",
            fontsize=9,
            color=ps.TEXT_PRIMARY,
        )
        ax.set_ylim(FLOOR_DB, CEIL_DB)
        ax.set_yticks([0, -20, -40])
        ax.set_yticklabels(["0", f"{MINUS}20", f"{MINUS}40"])
        ax.set_xlim(-90, 90)
    for ax in facets[:-1]:
        ax.tick_params(labelbottom=False)
    facets[-1].set_xticks(range(-90, 91, 30))
    facets[-1].set_xticklabels([f"{v}".replace("-", MINUS) for v in range(-90, 91, 30)])
    facets[-1].set_xlabel("Angle from broadside (degrees)")
    facets[1].set_ylabel("Relative power (dB)")
    facets[0].set_title("N = 64, three steering angles")

    path = ps.finish(
        fig,
        "beam_pattern.png",
        results_dir,
        subtitle=(
            "Uniform linear array, half-wavelength spacing, matched-filter (conjugate steering) "
            "weights, 0 dB at the steered angle. HPBW = measured half-power beamwidth."
        ),
    )
    print("wrote", path)


if __name__ == "__main__":
    main()
