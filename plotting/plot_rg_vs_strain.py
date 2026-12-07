#!/usr/bin/env python3
"""Compute and plot chain Rg vs Hencky strain for the extension trajectory."""

from __future__ import annotations

import csv
import math
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
DUMP = ROOT / "extension.lammpstrj"
VISCOSITY_CSV = ROOT / "viscosity_timeseries.csv"
NCHAINS = 32
NBEADS = 192


def read_strain_by_step():
    with VISCOSITY_CSV.open() as f:
        return {int(row["step"]): float(row["hencky_strain_z"])
                for row in csv.DictReader(f)}


def frame_iter():
    with DUMP.open() as f:
        while True:
            line = f.readline()
            if not line:
                return
            if line.strip() != "ITEM: TIMESTEP":
                raise ValueError(f"Unexpected dump header {line!r}")
            step = int(f.readline())
            if f.readline().strip() != "ITEM: NUMBER OF ATOMS":
                raise ValueError("Missing atom count")
            count = int(f.readline())
            if not f.readline().startswith("ITEM: BOX BOUNDS"):
                raise ValueError("Missing box bounds")
            bounds = [list(map(float, f.readline().split()[:2])) for _ in range(3)]
            lengths = [hi - lo for lo, hi in bounds]
            columns = f.readline().split()[2:]
            col = {name: i for i, name in enumerate(columns)}
            chain_positions = {mol: [] for mol in range(1, NCHAINS + 1)}
            for _ in range(count):
                a = f.readline().split()
                mol = int(a[col["mol"]])
                pos = [float(a[col[k]]) + int(a[col["i" + k]]) * lengths[d]
                       for d, k in enumerate(("x", "y", "z"))]
                chain_positions[mol].append(pos)
            yield step, chain_positions


def main():
    strain = read_strain_by_step()
    records = []
    for step, chains in frame_iter():
        if step not in strain:
            continue
        rgs = []
        for mol in range(1, NCHAINS + 1):
            xyz = chains[mol]
            if len(xyz) != NBEADS:
                raise ValueError(f"Molecule {mol} has {len(xyz)} beads at step {step}")
            center = [sum(p[d] for p in xyz) / NBEADS for d in range(3)]
            rg2 = sum(sum((p[d] - center[d]) ** 2 for d in range(3)) for p in xyz) / NBEADS
            rgs.append(math.sqrt(rg2))
        mean = sum(rgs) / len(rgs)
        sd = math.sqrt(sum((x - mean) ** 2 for x in rgs) / (len(rgs) - 1))
        records.append({"step": step, "hencky_strain_z": strain[step],
                        "mean_Rg_A": mean, "chain_to_chain_sd_Rg_A": sd,
                        "standard_error_mean_Rg_A": sd / math.sqrt(NCHAINS)})

    if not records:
        raise RuntimeError("No matching trajectory frames found")
    out_csv = ROOT / "rg_vs_strain.csv"
    with out_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

    x = [r["hencky_strain_z"] for r in records]
    y = [r["mean_Rg_A"] for r in records]
    sem = [r["standard_error_mean_Rg_A"] for r in records]
    errorbar_indices = list(range(0, len(x), 7))
    if errorbar_indices[-1] != len(x) - 1:
        errorbar_indices.append(len(x) - 1)
    plt.rcParams.update({"font.size": 12, "axes.labelsize": 13,
                         "xtick.labelsize": 11, "ytick.labelsize": 11,
                         "legend.fontsize": 11, "lines.linewidth": 1.5})
    fig, ax = plt.subplots(figsize=(6.7, 4.25), constrained_layout=True)
    ax.plot(x, y, color="C0", alpha=0.55, zorder=2)
    ax.errorbar([x[i] for i in errorbar_indices],
                [y[i] for i in errorbar_indices],
                yerr=[sem[i] for i in errorbar_indices],
                color="C0", marker="o", linestyle="none",
                markersize=4.2, markeredgecolor="black", markeredgewidth=0.7,
                ecolor="C0", elinewidth=1.0, capsize=2.2, capthick=1.0,
                zorder=3, label="Mean ± SE")
    ax.set_xlabel("Hencky strain, $\\epsilon_H$ (z extension)")
    ax.set_ylabel(r"Mean radius of gyration, $R_g$ (Å)")
    ax.grid(True, alpha=0.2, zorder=0)
    ax.legend(frameon=True, loc="best")

    png = ROOT / "rg_vs_strain.png"
    pdf = ROOT / "rg_vs_strain.pdf"
    fig.savefig(png, dpi=220, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    print(f"Frames: {len(records)}")
    print(f"Initial mean Rg: {y[0]:.3f} A at strain {x[0]:.4f}")
    print(f"Final mean Rg: {y[-1]:.3f} A at strain {x[-1]:.4f}")
    print(f"Wrote {out_csv}")
    print(f"Wrote {png}")
    print(f"Wrote {pdf}")


if __name__ == "__main__":
    main()
