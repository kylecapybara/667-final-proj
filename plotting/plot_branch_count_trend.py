#!/usr/bin/env python3
"""Verify the completed extensional branch-count series and plot the common endpoint."""

import argparse
import csv
import json
import tarfile
from collections import defaultdict
from pathlib import PurePosixPath

import matplotlib.pyplot as plt
import numpy as np

from summarize_pilot import RESULTS, member_data, verify_run, write_csv

ARCHIVE = RESULTS / "extensional_trend_data.tar.gz"
COUNTS = (1, 2, 3, 4)
ARMS = (8, 24)
STYLE = {8: ("#2474a6", "-", "o"), 24: ("#bd3434", "--", "s")}


def cell_id(aim, branches, arm):
    return f"{aim}_b{branches:02d}_a{arm:02d}"


def read_verified_runs():
    with tarfile.open(ARCHIVE, "r:gz") as archive:
        summary = json.loads(member_data(archive, "extensional_trends.json"))
        rows = summary["runs"]
        scope = summary["scope"]
        if (len(rows) != 51 or len({row["topology_seed"] for row in rows}) != 51 or
                summary["endpoint_hencky"] != [4.5, 5.0] or scope["branched_counts"] != list(COUNTS)):
            raise ValueError("Expected 51 independent strain-5 comparison runs")
        if sum(row["mode"] == "trend" for row in rows) != 24:
            raise ValueError("Expected 24 intermediate-branch results")
        for row in rows:
            if row["chains"] != 32:
                raise ValueError("Unexpected cell size")
            if row["rate_fs"] != scope["rate_fs"]:
                raise ValueError("Inconsistent axial rate")
            verify_run(archive, row)
    return rows


def summarize(rows, save_tables=True):
    with (RESULTS.parent / "source_cases.csv").open(newline="") as handle:
        geometry = {row["run_id"]: row for row in csv.DictReader(handle)}
    by_cell = defaultdict(list)
    run_rows = []
    for row in rows:
        late = row["late"]["corrected"]
        earlier = row["penultimate"]["corrected"]
        change = 100 * (late / earlier - 1)
        aim, branches, arm = ("shared", 0, 0)
        if row["cell"] != "linear":
            aim, branch_label, arm_label = row["cell"].split("_")
            branches, arm = int(branch_label[1:]), int(arm_label[1:])
        structure = geometry[PurePosixPath(row["source_restart"]).parent.name]
        record = dict(run=row["key"], condition=row["cell"], aim=aim, branch_points=branches,
                      beads_per_arm=arm, backbone_beads=int(structure["backbone_beads"]),
                      total_beads=int(structure["beads_per_chain"]),
                      branch_points_per_100_backbone_beads=float(structure["branch_points_per_100_backbone_beads"]),
                      replica=row["replica"], rate_per_s=row["rate_fs"] * 1e15,
                      eta_4p5_to_5_Pa_s=late, late_window_change_percent=change)
        by_cell[row["cell"]].append(record)
        run_rows.append(record)
    if save_tables:
        write_csv("trend_run_metrics.csv", run_rows)

    conditions = {}
    expected = {"linear"} | {cell_id(aim, branches, arm) for aim in ("aim1", "aim2")
                             for branches in COUNTS for arm in ARMS}
    if set(by_cell) != expected:
        raise ValueError("The 17-condition design is incomplete")
    for cell, group in by_cell.items():
        if sorted(row["replica"] for row in group) != [1, 2, 3]:
            raise ValueError(f"Unexpected replicate numbers for {cell}")
        values = np.array([row["eta_4p5_to_5_Pa_s"] for row in group])
        first = group[0]
        conditions[cell] = dict(
            condition=cell, aim=first["aim"], branch_points=first["branch_points"],
            beads_per_arm=first["beads_per_arm"], backbone_beads=first["backbone_beads"],
            total_beads=first["total_beads"],
            branch_points_per_100_backbone_beads=first["branch_points_per_100_backbone_beads"],
            replicas=len(group), endpoint_hencky_start=4.5,
            endpoint_hencky_stop=5.0, eta_mean_Pa_s=values.mean(),
            eta_replica_SD_Pa_s=values.std(ddof=1),
            runs_within_5_percent_between_late_windows=sum(
                abs(row["late_window_change_percent"]) <= 5 for row in group))
    if save_tables:
        ordered = sorted(conditions.values(), key=lambda row: (row["aim"] != "shared", row["aim"],
                                                               row["beads_per_arm"], row["branch_points"]))
        write_csv("trend_condition_summary.csv", ordered)
    return conditions


def plot_trend(conditions, replicas=None):
    fig, axes = plt.subplots(1, 2, figsize=(10.9, 4.85), sharey=True)
    reference = conditions["linear"]
    for ax, aim, title in zip(axes, ("aim1", "aim2"),
                              ("fixed total chain size", "fixed backbone length")):
        ax.grid(True, alpha=0.20, zorder=0)
        ax.set_axisbelow(True)
        ax.axhline(reference["eta_mean_Pa_s"], color="0.35", linestyle=":", linewidth=1, zorder=1)
        if replicas is None:
            ax.errorbar([0], [reference["eta_mean_Pa_s"]], yerr=[reference["eta_replica_SD_Pa_s"]],
                        fmt="D", color="black", markeredgecolor="black", markeredgewidth=0.8,
                        markersize=6, capsize=3, label="Linear control", zorder=3)
        else:
            ax.scatter(np.zeros(len(replicas["linear"])), replicas["linear"],
                       marker="D", color="black", edgecolors="black", linewidths=0.8,
                       s=30, alpha=0.65, label="Linear control", zorder=3)
        for arm, (color, line, marker) in STYLE.items():
            cells = [cell_id(aim, branches, arm) for branches in COUNTS]
            data = [conditions[cell] for cell in cells]
            means = [row["eta_mean_Pa_s"] for row in data]
            label = f"{arm} beads per arm"
            if replicas is None:
                sd = [row["eta_replica_SD_Pa_s"] for row in data]
                ax.plot(COUNTS, means, color=color, linestyle=line, alpha=0.5, zorder=2)
                ax.errorbar(COUNTS, means, yerr=sd, fmt=marker, markersize=7, color=color,
                            markeredgecolor="black", markeredgewidth=0.8, capsize=3,
                            label=label, zorder=3)
            else:
                y = np.array([replicas[cell] for cell in cells])
                ax.plot(COUNTS, means, color=color, linestyle=line, alpha=0.5, zorder=2)
                ax.scatter(np.repeat(COUNTS, y.shape[1]), y.ravel(), marker=marker, color=color,
                           s=34, edgecolors="black", linewidths=0.8, alpha=0.68, label=label, zorder=3)
        ax.set(xlabel="Branch points per chain", xlim=(-0.25, 4.25), xticks=range(5))
        ax.set_title(title, loc="left", fontsize=12)
    axes[0].set_ylabel("Apparent extensional viscosity (Pa·s)\nHencky strain 4.5–5")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.99), ncol=3, frameon=True)
    fig.subplots_adjust(left=0.106, right=0.98, top=0.82, bottom=0.13, wspace=0.12)
    stem = "extensional_branch_count_trend"
    if replicas is not None:
        stem += "_scatter"
    fig.savefig(RESULTS / (stem + ".png"), dpi=210)
    fig.savefig(RESULTS / (stem + ".pdf"))
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scatter", action="store_true", help="plot individual replicas without error bars")
    args = parser.parse_args()
    rows = read_verified_runs()
    conditions = summarize(rows, save_tables=not args.scatter)
    if args.scatter:
        replicas = defaultdict(list)
        for row in sorted(rows, key=lambda row: row["replica"]):
            replicas[row["cell"]].append(row["late"]["corrected"])
        plot_trend(conditions, replicas)
        print("Verified and plotted 51 individual runs, with the shared linear controls in both panels.")
    else:
        plot_trend(conditions)
        print("Verified all 51 raw pressure histories and plotted the 17-condition branch-count dataset.")


if __name__ == "__main__":
    main()
