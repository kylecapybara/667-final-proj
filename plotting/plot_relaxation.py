#!/usr/bin/env python3
"""Plot compact CG4 relaxation time series after the cluster analyzer finishes."""
import csv
import math
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
FIGURES = ROOT / "figures"
FIGURES.mkdir(exist_ok=True)

STRUCTURE = ROOT / "relaxation_structure_timeseries.csv"
THERMO = ROOT / "relaxation_thermo_timeseries.csv"
MANIFEST = ROOT / "case_table.csv"

METRICS = [
    ("Rg_A", "Radius of gyration (Å)", STRUCTURE),
    ("backbone_Ree_A", "Backbone end-to-end distance (Å)", STRUCTURE),
    ("R2_over_s_16_A2", r"Backbone $R^2(s)/s$ at $s=16$ (Å$^2$)", STRUCTURE),
    ("R2_over_s_32_A2", r"Backbone $R^2(s)/s$ at $s=32$ (Å$^2$)", STRUCTURE),
    ("R2_over_s_64_A2", r"Backbone $R^2(s)/s$ at $s=64$ (Å$^2$)", STRUCTURE),
    ("temperature_K", "Temperature (K)", THERMO),
    ("density_g_cm3", "Density (g cm$^{-3}$)", THERMO),
]

COLORS = plt.rcParams["axes.prop_cycle"].by_key()["color"]
MARKERS = {1: "o", 2: "s", 3: "^", 4: "D"}
LINESTYLES = {8: "-", 24: "--"}


def read_csv(path):
    with open(path, "r", newline="") as stream:
        return list(csv.DictReader(stream))


def manifest_rows():
    return {row["run_id"]: row for row in read_csv(MANIFEST)}


def grouped_series(path, value_name, manifest):
    """Return architecture -> step -> replicate -> value for one metric."""
    architecture = defaultdict(lambda: defaultdict(dict))
    for row in read_csv(path):
        meta = manifest[row["run_id"]]
        key = (meta["aim"], int(meta["branches"]), int(meta["arm_beads"]))
        step = int(row["step"])
        value = float(row[value_name])
        # Thermodynamic output is sampled every 1,000 steps; downsample it to
        # the structural trajectory cadence for a compact stationarity figure.
        if path == THERMO and step % 10000:
            continue
        architecture[key][step][int(meta["replica"])] = value
    return architecture


def mean_sd(replica_values):
    values = list(replica_values.values())
    mean = sum(values) / float(len(values))
    if len(values) < 2:
        return mean, 0.0
    variance = sum((value - mean) ** 2 for value in values) / float(len(values) - 1)
    return mean, math.sqrt(variance)


def add_series(axis, key, steps, mean, sd, label, color, marker, linestyle):
    x = [step / 1e6 for step in steps]
    axis.plot(x, mean, color=color, linestyle=linestyle, alpha=0.5, zorder=2)
    axis.scatter(x, mean, color=color, marker=marker, edgecolors="black",
                 linewidths=0.6, s=12, label=label, zorder=3)
    lower = [m - d for m, d in zip(mean, sd)]
    upper = [m + d for m, d in zip(mean, sd)]
    axis.fill_between(x, lower, upper, color=color, alpha=0.10, linewidth=0, zorder=1)


def main():
    manifest = manifest_rows()
    figures = {}
    for value_name, ylabel, path in METRICS:
        grouped = grouped_series(path, value_name, manifest)
        for aim in ("aim1", "aim2"):
            figure = figures.get(aim)
            if figure is None:
                figure, axes = plt.subplots(4, 2, figsize=(13, 12), sharex=True)
                figures[aim] = (figure, axes.ravel())
            axes = figures[aim][1]
            axis = axes[METRICS.index((value_name, ylabel, path))]
            for key in sorted(k for k in grouped if k[0] == aim):
                unused_aim, branches, arm = key
                step_map = grouped[key]
                steps = sorted(step_map)
                values = [mean_sd(step_map[step]) for step in steps]
                means = [item[0] for item in values]
                sds = [item[1] for item in values]
                label = "%d branch%s, %d-bead arms" % (
                    branches, "" if branches == 1 else "es", arm)
                add_series(axis, key, steps, means, sds, label,
                           COLORS[(branches - 1) % len(COLORS)], MARKERS[branches],
                           LINESTYLES[arm])

            # Add the shared linear baseline to every trend panel.
            linear_key = ("shared_linear_control", 0, 0)
            if linear_key in grouped:
                step_map = grouped[linear_key]
                steps = sorted(step_map)
                values = [mean_sd(step_map[step]) for step in steps]
                means = [item[0] for item in values]
                sds = [item[1] for item in values]
                add_series(axis, linear_key, steps, means, sds, "Linear control",
                           "black", "o", ":")

            axis.set_ylabel(ylabel)
            axis.grid(True, alpha=0.2, zorder=0)
            axis.set_xlim(left=0)
            if value_name == "temperature_K":
                axis.axhline(500, color="0.35", linewidth=0.8, linestyle="--", zorder=1)
            if value_name == "density_g_cm3":
                axis.axhline(0.72, color="0.35", linewidth=0.8, linestyle="--", zorder=1)

    for aim, (figure, axes) in figures.items():
        axes[-1].set_visible(False)
        for axis in axes[:6]:
            axis.set_xlabel("Cumulative timestep (million steps)")
        axes[6].set_xlabel("Cumulative timestep (million steps)")
        handles, labels = axes[0].get_legend_handles_labels()
        figure.legend(handles, labels, loc="upper center", ncol=3, frameon=True,
                      bbox_to_anchor=(0.5, 0.995))
        figure.tight_layout(rect=(0.03, 0.03, 0.99, 0.93))
        base = FIGURES / ("relaxation_%s_stationarity" % aim)
        figure.savefig(str(base) + ".png", dpi=220, bbox_inches="tight")
        figure.savefig(str(base) + ".pdf", bbox_inches="tight")
        plt.close(figure)


if __name__ == "__main__":
    main()
