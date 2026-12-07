#!/usr/bin/env python3
"""Plot thermo and backbone conformation metrics against LAMMPS timestep."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt

import analyze_relaxation as analysis


ROOT = Path(__file__).resolve().parent
FULL_STAGE_START = 110_798
MSID_S = (16, 64, 128)


def read_structure_timeseries():
    rows = []
    for step, coords, mols in analysis.frame_iter():
        chains, r2_over_s = analysis.structure_for_frame(coords, mols)
        rg = sum(v[0] for v in chains) / len(chains)
        row = {"step": step, "rg_A": rg}
        for s in MSID_S:
            row[f"msid_s{s}_A2"] = r2_over_s[s] * s
        rows.append(row)
    return rows


def main():
    thermo = analysis.read_thermo()
    structure = read_structure_timeseries()
    if not thermo or not structure:
        raise RuntimeError("Could not read thermo log or trajectory")

    csv_path = ROOT / "plot_timeseries.csv"
    with csv_path.open("w", newline="") as f:
        fields = ["step", "temperature_K", "density_g_cm3", "Rg_A",
                  "MSID_s16_A2", "MSID_s64_A2", "MSID_s128_A2"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        by_step = {row["step"]: row for row in structure}
        thermo_by_step = {int(row["step"]): row for row in thermo}
        for step in sorted(set(by_step) | set(thermo_by_step)):
            t = thermo_by_step.get(step, {})
            s = by_step.get(step, {})
            writer.writerow({
                "step": step,
                "temperature_K": t.get("temp", ""),
                "density_g_cm3": t.get("density", ""),
                "Rg_A": s.get("rg_A", ""),
                "MSID_s16_A2": s.get("msid_s16_A2", ""),
                "MSID_s64_A2": s.get("msid_s64_A2", ""),
                "MSID_s128_A2": s.get("msid_s128_A2", ""),
            })

    plt.rcParams.update({"font.size": 10, "axes.labelsize": 10,
                         "legend.fontsize": 8.5, "lines.linewidth": 1.15})
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.0), constrained_layout=True)
    ax_t, ax_rho, ax_msid, ax_rg = axes.flat

    steps_t = [r["step"] for r in thermo]
    ax_t.plot(steps_t, [r["temp"] for r in thermo], color="C0", alpha=0.65,
              zorder=2, label="LAMMPS thermo")
    ax_t.axhline(500, color="C0", ls="--", lw=1, label="500 K target")
    ax_t.set_ylabel("Temperature (K)")
    ax_t.set_xlabel("LAMMPS timestep")

    ax_rho.plot(steps_t, [r["density"] for r in thermo], color="C1", alpha=0.75,
                zorder=2, label="LAMMPS thermo")
    ax_rho.axhline(0.72, color="C1", ls="--", lw=1, label="0.72 g cm$^{-3}$ target")
    ax_rho.set_ylabel(r"Density (g cm$^{-3}$)")
    ax_rho.set_xlabel("LAMMPS timestep")
    ax_rho.set_ylim(0.7197, 0.7203)

    steps_s = [r["step"] for r in structure]
    for i, s in enumerate(MSID_S):
        values = [r[f"msid_s{s}_A2"] for r in structure]
        ax_msid.plot(steps_s, values, color=f"C{i+2}", alpha=0.45, zorder=2)
        ax_msid.plot(steps_s, values, color=f"C{i+2}", marker=("o", "s", "^")[i],
                     linestyle="none", markersize=3.2, markeredgecolor="black",
                     markeredgewidth=0.45, zorder=3, label=f"s = {s} beads")
    ax_msid.set_ylabel(r"Backbone MSID, $\langle R^2(s)\rangle$ (Å$^2$)")
    ax_msid.set_xlabel("LAMMPS timestep")

    ax_rg.plot(steps_s, [r["rg_A"] for r in structure], color="C5", alpha=0.45,
               zorder=2)
    ax_rg.plot(steps_s, [r["rg_A"] for r in structure], color="C5", marker="D",
               linestyle="none", markersize=3.2, markeredgecolor="black",
               markeredgewidth=0.45, zorder=3, label="32-chain mean")
    ax_rg.set_ylabel(r"Mean radius of gyration, $R_g$ (Å)")
    ax_rg.set_xlabel("LAMMPS timestep")

    for ax in axes.flat:
        label = "Full CG4 table begins" if ax is ax_t else None
        ax.axvline(FULL_STAGE_START, color="0.25", ls=":", lw=1.0,
                   zorder=1, label=label)
        ax.grid(True, alpha=0.2, zorder=0)
        ax.set_xlim(0, max(steps_t[-1], steps_s[-1]))
        ax.ticklabel_format(axis="x", style="sci", scilimits=(6, 6), useMathText=True)
    for ax in axes.flat:
        ax.legend(frameon=True, loc="best")

    png = ROOT / "simulation_results_vs_timestep.png"
    pdf = ROOT / "simulation_results_vs_timestep.pdf"
    fig.savefig(png, dpi=220, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    print(f"Wrote {png}")
    print(f"Wrote {pdf}")
    print(f"Wrote {csv_path}")


if __name__ == "__main__":
    main()
