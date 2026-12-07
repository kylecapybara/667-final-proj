#!/usr/bin/env python3
"""Plot transient viscosity and chain size across the eight CG4 architectures."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "analysis_data"
BRANCHES = (1, 2, 3, 4)
ARMS = (8, 24)
COLORS = {branch: f"C{branch - 1}" for branch in BRANCHES}
FIGSIZE = (10.0, 4.25)


def read_csv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def select(rows, arm, branch):
    return [r for r in rows if int(r["arm_beads"]) == arm and
            int(r["branch_points"]) == branch]


def setup_axes(axes, ylabel):
    for ax, arm in zip(axes, ARMS):
        ax.set_xlim(0, 1.5)
        ax.set_xlabel("Hencky strain, $\\epsilon_H$ (z extension)")
        ax.set_title(f"{arm}-bead side arms")
        ax.grid(True, alpha=0.2, zorder=0)
    axes[0].set_ylabel(ylabel)


def plot_viscosity():
    raw = read_csv(DATA / "viscosity_raw.csv")
    binned = read_csv(DATA / "viscosity_binned.csv")
    plt.rcParams.update({"font.size": 11, "axes.labelsize": 12,
                         "xtick.labelsize": 10, "ytick.labelsize": 10,
                         "legend.fontsize": 9, "lines.linewidth": 1.4})
    fig, axes = plt.subplots(1, 2, figsize=FIGSIZE, sharey=True,
                             constrained_layout=True)
    setup_axes(axes, r"Transient extensional viscosity, $\eta_E^+$ (Pa s)")
    for ax, arm in zip(axes, ARMS):
        for branch in BRANCHES:
            color = COLORS[branch]
            raw_case = select(raw, arm, branch)
            binned_case = select(binned, arm, branch)
            x_raw = [float(r["hencky_strain_z"]) for r in raw_case]
            y_raw = [float(r["transient_viscosity_Pa_s"]) for r in raw_case]
            x_bin = [float(r["hencky_strain_z"]) for r in binned_case]
            y_bin = [float(r["mean_transient_viscosity_Pa_s"]) for r in binned_case]
            ax.plot(x_raw, y_raw, color=color, linewidth=0.65, alpha=0.17,
                    zorder=1)
            ax.plot(x_bin, y_bin, color=color, alpha=0.62, linewidth=1.5,
                    zorder=2)
            ax.scatter(x_bin, y_bin, color=color, marker="s", s=28,
                       edgecolors="black", linewidths=0.65, zorder=3,
                       label=f"{branch} branch point" + ("s" if branch != 1 else ""))
        ax.legend(frameon=True, loc="upper left", title="Per chain")
    for ax in axes:
        ax.axhline(0, color="0.35", linewidth=0.7, zorder=0)
    fig.savefig(ROOT / "viscosity_by_architecture.png", dpi=240,
                bbox_inches="tight")
    fig.savefig(ROOT / "viscosity_by_architecture.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_rg():
    rows = read_csv(DATA / "rg_timeseries.csv")
    plt.rcParams.update({"font.size": 11, "axes.labelsize": 12,
                         "xtick.labelsize": 10, "ytick.labelsize": 10,
                         "legend.fontsize": 9, "lines.linewidth": 1.4})
    fig, axes = plt.subplots(1, 2, figsize=FIGSIZE, sharey=True,
                             constrained_layout=True)
    setup_axes(axes, r"Mean chain radius of gyration, $R_g$ (Å)")
    for ax, arm in zip(axes, ARMS):
        for branch in BRANCHES:
            color = COLORS[branch]
            series = select(rows, arm, branch)
            x = np.asarray([float(r["hencky_strain_z"]) for r in series])
            mean = np.asarray([float(r["mean_Rg_A"]) for r in series])
            sem = np.asarray([float(r["sem_across_chains_A"]) for r in series])
            ax.plot(x, mean, color=color, alpha=0.5, linewidth=1.3, zorder=2)
            sample = np.linspace(0, len(x) - 1, 30).round().astype(int)
            ax.errorbar(x[sample], mean[sample], yerr=sem[sample],
                        color=color, marker="o", linestyle="none",
                        markersize=3.5, markeredgecolor="black",
                        markeredgewidth=0.55, ecolor=color, elinewidth=0.8,
                        capsize=1.8, capthick=0.8, zorder=3,
                        label=f"{branch} branch point" + ("s" if branch != 1 else ""))
        ax.legend(frameon=True, loc="upper left", title="Per chain")
        ax.text(0.98, 0.04, "Bars: within-frame chain SEM",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=8,
                color="0.3")
    fig.savefig(ROOT / "rg_by_architecture.png", dpi=240,
                bbox_inches="tight")
    fig.savefig(ROOT / "rg_by_architecture.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    plot_viscosity()
    plot_rg()
    print("Wrote viscosity_by_architecture.png/.pdf and rg_by_architecture.png/.pdf")
