"""Print the headline numbers of results/*.csv as Markdown tables (the ones used in the README).

Run the sweep scripts first, then ``python scripts/summarize_results.py``.
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from statistics import NormalDist

DEFAULT_DIR = Path(__file__).resolve().parent.parent / "results"
MIN_EVENTS = 10  # same rule as the figure: fewer failed blocks than this is not a usable estimate
TARGETS = (("ber", 1e-3), ("bler", 1e-2), ("bler", 1e-3))  # (error measure, level)
MIMO_SNRS = (10.0, 20.0)
LABELS = {"polar": "Polar SC (256,128)", "ldpc": "LDPC min-sum (256,128)"}
MIMO_LABELS = {"none": "No precoding", "mrt": "MRT", "zf": "ZF", "rzf": "RZF"}
SUPERSCRIPT = str.maketrans("0123456789-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻")


def power_of_ten(value: float) -> str:
    return "10" + str(round(math.log10(value))).translate(SUPERSCRIPT)


def read_rows(path: Path) -> list[dict[str, str]]:
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


def ebn0_at(rows: list[dict[str, str]], scheme: str, field: str, target: float) -> float | None:
    """Eb/N0 at which a coded BER or BLER curve crosses ``target`` (log-linear interpolation)."""
    points = [
        (float(r["ebn0_db"]), float(r[field]))
        for r in rows
        if r["scheme"] == scheme and int(r["block_errors"]) >= MIN_EVENTS
    ]
    for (x0, y0), (x1, y1) in zip(points, points[1:], strict=False):
        if y0 >= target > y1 > 0:
            share = (math.log10(y0) - math.log10(target)) / (math.log10(y0) - math.log10(y1))
            return x0 + share * (x1 - x0)
    return None


def uncoded_qpsk_ebn0(ber: float) -> float:
    """Eb/N0 (dB) at which Gray QPSK reaches ``ber``: BER = Q(sqrt(2 Eb/N0))."""
    z = NormalDist().inv_cdf(1.0 - ber)
    return 10.0 * math.log10(z * z / 2.0)


def coded_table(rows: list[dict[str, str]]) -> str:
    heads = [f"Eb/N0 at {field.upper()} {power_of_ten(level)}" for field, level in TARGETS]
    lines = ["| Scheme | " + " | ".join(heads) + " |", "|---|" + "---:|" * len(TARGETS)]
    theory = [
        f"{uncoded_qpsk_ebn0(level):.1f} dB" if field == "ber" else "n/a"
        for field, level in TARGETS
    ]
    lines.append("| Uncoded QPSK (theory) | " + " | ".join(theory) + " |")
    for scheme, label in LABELS.items():
        cells = []
        for field, level in TARGETS:
            value = ebn0_at(rows, scheme, field, level)
            cells.append("n/a" if value is None else f"{value:.1f} dB")
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def mimo_table(rows: list[dict[str, str]]) -> str:
    columns = [f"Sum rate @ {s:g} dB" for s in MIMO_SNRS] + [f"BER @ {s:g} dB" for s in MIMO_SNRS]
    lines = ["| Precoder | " + " | ".join(columns) + " |", "|---|" + "---:|" * len(columns)]
    for key, label in MIMO_LABELS.items():
        by_snr = {float(r["snr_db"]): r for r in rows if r["precoder"] == key}
        rates = [f"{float(by_snr[s]['sum_rate_bit_s_hz']):.1f}" for s in MIMO_SNRS]
        bers = []
        for s in MIMO_SNRS:
            ber = float(by_snr[s]["ber"])
            bers.append("0" if ber == 0 else f"{ber:.1e}")
        lines.append(f"| {label} | " + " | ".join(rates + bers) + " |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_DIR)
    args = parser.parse_args()
    print(coded_table(read_rows(args.results_dir / "ber_coded_awgn.csv")))
    print()
    print(mimo_table(read_rows(args.results_dir / "mimo_downlink.csv")))


if __name__ == "__main__":
    main()
