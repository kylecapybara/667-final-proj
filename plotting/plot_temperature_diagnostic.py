#!/usr/bin/env python3
"""Compare measured DPD temperatures at matched physical time steps."""
import csv
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
FIGURES = ROOT / "figures"
FIGURES.mkdir(exist_ok=True)

COLORS = {20: plt.rcParams["axes.prop_cycle"].by_key()["color"][0],
          10: plt.rcParams["axes.prop_cycle"].by_key()["color"][1]}
MARKERS = {20: "o", 10: "s"}
CASES = [
    ("linear", "Linear control"),
    ("branched_2x8", "Branched case (2 × 8-bead arms)"),
]


def read_rows(case):
    path = ROOT / "thermostat_cases" / case / "temperature_blocks.dat"
    rows = []
    with path.open() as f:
        for line in f:
            fields = line.split()
            if len(fields) >= 2:
                try:
                    rows.append((int(float(fields[0])), float(fields[1])))
                except ValueError:
                    pass
    return rows


def manifest_rows():
    with (ROOT / "thermostat_diagnostic_manifest.csv").open(newline="") as f:
        return {row["case"]: row for row in csv.DictReader(f)}


def main():
    manifest = manifest_rows()
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.2), sharey=True)
    for axis, (label, panel_label) in zip(axes, CASES):
        for dt in (20, 10):
            case = label + "_dt" + str(dt)
            row = manifest[case]
            points = read_rows(case)
            start = 1436011
            x = [(step - start) * dt / 1e6 for step, temp in points]
            y = [temp for step, temp in points]
            color = COLORS[dt]
            axis.plot(x, y, color=color, linestyle="-" if dt == 20 else "--",
                      alpha=0.5, zorder=2)
            axis.scatter(x, y, color=color, marker=MARKERS[dt],
                         edgecolors="black", linewidths=0.55, s=14,
                         label="%d fs" % dt, zorder=3)
        axis.axhline(500.0, color="0.3", linestyle=":", linewidth=1.0,
                     label="500 K target", zorder=1)
        axis.set_title(panel_label, fontsize=10)
        axis.set_xlabel("Elapsed time from saved restart (ns)")
        axis.grid(True, alpha=0.2, zorder=0)
        axis.legend(frameon=True)
    axes[0].set_ylabel("100 ps block-mean temperature (K)")
    axes[0].set_ylim(480, 530)
    fig.tight_layout()
    fig.savefig(FIGURES / "dpd_temperature_timestep_comparison.png",
                dpi=220, bbox_inches="tight")
    fig.savefig(FIGURES / "dpd_temperature_timestep_comparison.pdf",
                bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
