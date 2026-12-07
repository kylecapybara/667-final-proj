#!/usr/bin/env python3
"""Plot the selected shear architectures across five balanced relaxations."""
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
BASE_STEP = 1436011
DT_FS = 10
METRICS = [
    ("Rg_A", "Radius of gyration (Å)"),
    ("backbone_Ree_A", "Backbone end-to-end distance (Å)"),
    ("R2_over_s_64_A2", r"Backbone $\langle R^2(s)\rangle/s$, $s=64$ (Å$^2$)"),
]
GROUPS = [
    ("linear", "Linear control", "#333333", "o", "cg4_shear_linear"),
    ("aim1_low", "Aim 1: 1 branch × 8 beads", "#0072B2", "s", "cg4_shear_aim1_b01_a08"),
    ("aim1_high", "Aim 1: 4 branches × 24 beads", "#D55E00", "^", "cg4_shear_aim1_b04_a24"),
    ("aim2_low", "Aim 2: 1 branch × 8 beads", "#009E73", "v", "cg4_shear_aim2_b01_a08"),
    ("aim2_high", "Aim 2: 4 branches × 24 beads", "#CC79A7", "D", "cg4_shear_aim2_b04_a24"),
]
SOURCES = ["extension_structure_timeseries.csv",
           "extension2_structure_timeseries.csv",
           "extension3_structure_timeseries.csv",
           "extension4_structure_timeseries.csv",
           "extension5_structure_timeseries.csv"]


def group_name(run_id):
    for key, label, color, marker, prefix in GROUPS:
        if run_id.startswith(prefix + "_r"):
            return key
    return None


def read_series():
    values = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for filename in SOURCES:
        with (ROOT / filename).open(newline="") as f:
            for row in csv.DictReader(f):
                if row["source"] not in ("extension", "extension2", "extension3", "extension4", "extension5"):
                    continue
                group = group_name(row["run_id"])
                if group is None:
                    continue
                step = int(row["step"])
                time_ns = (step - BASE_STEP) * DT_FS / 1e6
                for metric, unused in METRICS:
                    values[group][metric][time_ns].append(float(row[metric]))
    return values


def main():
    data = read_series()
    fig, axes = plt.subplots(3, 1, figsize=(8.4, 8.0), sharex=True)
    for axis, (metric, ylabel) in zip(axes, METRICS):
        axis.grid(True, alpha=0.2, zorder=0)
        for key, label, color, marker, prefix in GROUPS:
            times = sorted(data[key][metric])
            means = [sum(data[key][metric][t]) / len(data[key][metric][t]) for t in times]
            sds = []
            for t in times:
                ys = data[key][metric][t]
                m = sum(ys) / float(len(ys))
                sd = ((sum((y - m) ** 2 for y in ys) / (len(ys) - 1)) ** 0.5
                      if len(ys) > 1 else 0.0)
                sds.append(sd)
            axis.plot(times, means, color=color, linewidth=1.1, alpha=0.75,
                      zorder=2, label=label if metric == METRICS[0][0] else None)
            axis.scatter(times, means, color=color, marker=marker, s=12,
                         edgecolors="black", linewidths=0.35, zorder=3)
            axis.fill_between(times,
                              [m - sd for m, sd in zip(means, sds)],
                              [m + sd for m, sd in zip(means, sds)],
                              color=color, alpha=0.10, linewidth=0, zorder=1)
        for boundary in (26.50426, 53.00852, 79.51278, 106.01704):
            axis.axvline(boundary, color="0.4", linestyle="--", linewidth=0.8,
                         alpha=0.7, zorder=0)
        axis.set_ylabel(ylabel)
        axis.margins(x=0.01)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncol=3, fontsize=8,
               loc="upper center", bbox_to_anchor=(0.5, 1.0))
    axes[-1].set_xlabel("Elapsed relaxation time after original full-stage restart (ns)")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    out = ROOT / "figures"
    out.mkdir(exist_ok=True)
    fig.savefig(out / "selected_stationarity_history.png", dpi=220, bbox_inches="tight")
    fig.savefig(out / "selected_stationarity_history.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
