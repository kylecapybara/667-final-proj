#!/usr/bin/env python3
"""Plot raw and 0.05-strain-binned transient extensional viscosity."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
BIN_SIZE = 50  # 50 raw samples correspond to approximately 0.05 Hencky strain.


def main():
    with (ROOT / "viscosity_timeseries.csv").open() as f:
        rows = list(csv.DictReader(f))
    strain = [float(r["hencky_strain_z"]) for r in rows]
    eta = [float(r["transient_extensional_viscosity_Pa_s"]) for r in rows]

    binned_strain = []
    binned_eta = []
    for start in range(0, len(rows), BIN_SIZE):
        stop = min(start + BIN_SIZE, len(rows))
        binned_strain.append(sum(strain[start:stop]) / (stop - start))
        binned_eta.append(sum(eta[start:stop]) / (stop - start))

    plt.rcParams.update({"font.size": 12, "axes.labelsize": 13,
                         "xtick.labelsize": 11, "ytick.labelsize": 11,
                         "legend.fontsize": 11, "lines.linewidth": 1.5})
    fig, ax = plt.subplots(figsize=(6.7, 4.25), constrained_layout=True)
    ax.plot(strain, eta, color="C1", alpha=0.2, linewidth=0.8, zorder=1)
    ax.plot(binned_strain, binned_eta, color="C1", alpha=0.65, zorder=2)
    ax.plot(binned_strain, binned_eta, color="C1", marker="s", linestyle="none",
            markersize=5.2, markeredgecolor="black", markeredgewidth=0.7,
            zorder=3, label="0.05-strain mean")
    ax.set_xlabel("Hencky strain, $\\epsilon_H$ (z extension)")
    ax.set_ylabel(r"Transient extensional viscosity, $\eta_E^+$ (Pa s)")
    ax.grid(True, alpha=0.2, zorder=0)
    ax.legend(frameon=True, loc="best")
    ax.set_xlim(0, 1.0)

    png = ROOT / "transient_viscosity_vs_strain.png"
    pdf = ROOT / "transient_viscosity_vs_strain.pdf"
    fig.savefig(png, dpi=220, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    print(f"Wrote {png}")
    print(f"Wrote {pdf}")


if __name__ == "__main__":
    main()
