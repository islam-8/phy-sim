"""Shared figure style for the result plots (validated light-surface palette, quiet marks)."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def default_results_dir(quick: bool) -> Path:
    """Full runs refresh the committed results; quick smoke runs go to results/quick/."""
    return RESULTS_DIR / "quick" if quick else RESULTS_DIR


SURFACE = "#ffffff"
TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#ececec"
AXIS = "#c8c8c8"

# Categorical slots 1-3 of the validated palette (CVD-safe in this order, light surface).
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
REFERENCE = "#8a8a8a"  # neutral grey for baselines and theory

LINE_WIDTH = 1.6  # ~2 px at 100 dpi-equivalent; round caps and joins
MARKER_SIZE = 5.5  # ~8 px marker with a surface-coloured ring


def apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "axes.edgecolor": AXIS,
            "axes.labelcolor": TEXT_SECONDARY,
            "axes.titlecolor": TEXT_PRIMARY,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "grid.linestyle": "-",
            "xtick.color": TEXT_SECONDARY,
            "ytick.color": TEXT_SECONDARY,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "text.color": TEXT_PRIMARY,
            "font.family": "DejaVu Sans",
            "legend.frameon": False,
            "legend.fontsize": 9,
            "lines.solid_capstyle": "round",
            "lines.solid_joinstyle": "round",
        }
    )


def plot_series(
    ax, x, y, color, label, marker="o", linestyle="-", zorder=3, linewidth=LINE_WIDTH, hollow=None
):
    """One line with ringed markers; a surface-coloured ring keeps overlapping marks legible.

    ``hollow`` is an optional boolean sequence (one entry per point): those markers are drawn
    as an outline only, e.g. for points that rest on few observed errors.
    """
    (line,) = ax.plot(
        x,
        y,
        color=color,
        label=label,
        marker=marker,
        linestyle=linestyle,
        linewidth=linewidth,
        markersize=MARKER_SIZE,
        markeredgecolor=SURFACE,
        markeredgewidth=1.2,
        zorder=zorder,
    )
    if hollow is not None and any(hollow):
        xs, ys = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        mask = np.asarray(hollow, dtype=bool)
        # cover the filled marker with a surface-coloured one, then ring it in the series colour
        ax.plot(
            xs[mask],
            ys[mask],
            linestyle="none",
            marker=marker,
            markersize=MARKER_SIZE,
            markerfacecolor=SURFACE,
            markeredgecolor=color,
            markeredgewidth=1.3,
            zorder=zorder + 0.1,
        )
    return line


def direct_label(ax, x, y, text, dx=6, dy=0, ha="left"):
    """Label the end of a series in the primary text colour (colour is carried by the mark)."""
    ax.annotate(
        text,
        (x, y),
        xytext=(dx, dy),
        textcoords="offset points",
        va="center",
        ha=ha,
        fontsize=9,
        color=TEXT_PRIMARY,
    )


def finish(fig, name: str, results_dir: Path, subtitle: str | None = None) -> Path:
    if subtitle:
        fig.text(0.01, 0.005, subtitle, fontsize=8, color=TEXT_SECONDARY, ha="left", va="bottom")
    results_dir.mkdir(parents=True, exist_ok=True)
    path = results_dir / name
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path
