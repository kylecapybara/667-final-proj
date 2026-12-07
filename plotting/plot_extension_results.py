#!/usr/bin/env python3
"""Plot stress difference and transient extensional viscosity vs Hencky strain."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent


def main():
    with (ROOT / "viscosity_timeseries.csv").open() as f:
        rows = list(csv.DictReader(f))
    strain = [float(r["hencky_strain_z"]) for r in rows]
    stress = [float(r["baseline_corrected_stress_difference_atm"]) for r in rows]
    eta = [float(r["transient_extensional_viscosity_Pa_s"]) for r in rows]
    bin_size = 50
    binned_strain = []
    binned_stress = []
    binned_eta = []
    for start in range(0, len(rows), bin_size):
        stop = min(start + bin_size, len(rows))
        binned_strain.append(sum(strain[start:stop]) / (stop - start))
        binned_stress.append(sum(stress[start:stop]) / (stop - start))
        binned_eta.append(sum(eta[start:stop]) / (stop - start))

    plt.rcParams.update({"font.size": 10, "axes.labelsize": 10,
                         "legend.fontsize": 9, "lines.linewidth": 1.2})
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), constrained_layout=True)
    series = [
        (axes[0], stress, binned_stress, "C0", "o",
         r"Baseline-corrected $\Delta\Sigma_E$ (atm)"),
        (axes[1], eta, binned_eta, "C1", "s",
         r"Transient $\eta_E^+$ (Pa s)"),
    ]
    for ax, values, smooth, color, marker, ylabel in series:
        ax.plot(strain, values, color=color, alpha=0.22, zorder=2,
                label="Raw 10-step samples")
        ax.plot(binned_strain, smooth, color=color, marker=marker, linestyle="-",
                markersize=4, markeredgecolor="black", markeredgewidth=0.6,
                zorder=3, label="Mean in 0.05-strain bins")
        ax.set_xlabel("Hencky strain, $\\epsilon_H$ (z extension)")
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.2, zorder=0)
        ax.legend(frameon=True, loc="best")
        ax.set_xlim(0, 1.0)

    png = ROOT / "extensional_viscosity_vs_strain.png"
    pdf = ROOT / "extensional_viscosity_vs_strain.pdf"
    fig.savefig(png, dpi=220, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    print(f"Wrote {png}")
    print(f"Wrote {pdf}")


if __name__ == "__main__":
    main()
