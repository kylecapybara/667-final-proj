#!/usr/bin/env python3
"""Verify the completed uniaxial extensional collection and export fixed-protocol results."""

import json
import tarfile
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import t

from summarize_pilot import GROUPS, RESULTS, member_data, verify_run, write_csv

ARCHIVE = RESULTS / "extensional_collection_data.tar.gz"
FACTORS = ((1, 8), (1, 24), (4, 8), (4, 24))
STYLE = {
    (1, 8): ("#2474a6", "-", "o", "1 branch, 8 beads/arm"),
    (1, 24): ("#2474a6", "--", "s", "1 branch, 24 beads/arm"),
    (4, 8): ("#bd3434", "-", "o", "4 branches, 8 beads/arm"),
    (4, 24): ("#bd3434", "--", "s", "4 branches, 24 beads/arm"),
    (0, 0): ("black", ":", "D", "Linear control"),
}


def cell_id(aim, branches, arm):
    return f"{aim}_b{branches:02d}_a{arm:02d}" if branches else "linear"


def load_data():
    with tarfile.open(ARCHIVE, "r:gz") as archive:
        collection = json.loads(member_data(archive, "extensional_comparison.json"))
        pilot = json.loads(member_data(archive, "pilot_review.json"))
        startup = json.loads(member_data(archive, "startup_controls.json"))
        scope = collection["scope"]
        if collection["endpoint_hencky"] != [4.5, 5.0] or scope["primary_hencky_window"] != [4.5, 5.0]:
            raise ValueError("Unexpected analysis window")
        rows = collection["runs"]
        if (len(rows) != 27 or len({row["topology_seed"] for row in rows}) != 27 or
                any(row["chains"] != 32 or row["rate_fs"] != scope["rate_fs"] for row in rows)):
            raise ValueError("Unexpected size, rate, or replication")
        if sum(row["mode"] == "production" for row in rows) != 18:
            raise ValueError("Unexpected production count")
        supplementary = [row for group in GROUPS for row in pilot[group]] + startup["controls"]
        all_runs = {row["key"]: row for row in supplementary + rows}
        if len(all_runs) != 42:
            raise ValueError("Missing diagnostics from the full archive")
        curves = {key: verify_run(archive, row) for key, row in all_runs.items()}
    return rows, startup, curves


def summarize(rows):
    by_cell = defaultdict(list)
    replicas = []
    for row in rows:
        late = row["late"]["corrected"]
        prev = row["penultimate"]["corrected"]
        drift = 100 * (late / prev - 1)
        by_cell[row["cell"]].append((row["replica"], late, drift))
        replicas.append(dict(
            run=row["key"], condition=row["cell"], replica=row["replica"],
            topology_seed=row["topology_seed"], rate_per_s=row["rate_fs"] * 1e15,
            chains=row["chains"], sampled_hencky_end=row["hencky_last"],
            eta_hencky_4_to_4p5_Pa_s=prev, eta_hencky_4p5_to_5_Pa_s=late,
            eta_raw_hencky_4p5_to_5_Pa_s=row["late"]["raw"],
            late_window_change_percent=drift, mean_temperature_K=row["mean_temperature_K"],
            minimum_face_height_A=row["minimum_face_height_A"]))
    write_csv("collection_run_metrics.csv", replicas)

    expected = {"linear"} | {cell_id(aim, *factors) for aim in ("aim1", "aim2") for factors in FACTORS}
    if set(by_cell) != expected:
        raise ValueError("Incomplete crossed design")
    data = {}
    result = []
    base = np.mean([value for _, value, _ in by_cell["linear"]])
    for cell in sorted(by_cell):
        group = sorted(by_cell[cell])
        if [replica for replica, _, _ in group] != [1, 2, 3]:
            raise ValueError(f"Expected three independent runs per condition in {cell}")
        means = np.array([value for _, value, _ in group])
        drift = np.array([value for _, _, value in group])
        data[cell] = means
        result.append(dict(condition=cell, replicas=3, endpoint_hencky_start=4.5,
                           endpoint_hencky_stop=5.0, eta_mean_Pa_s=means.mean(),
                           eta_replica_SD_Pa_s=means.std(ddof=1),
                           difference_from_linear_percent=100 * (means.mean() / base - 1),
                           runs_within_5_percent_between_late_windows=int((np.abs(drift) <= 5).sum()),
                           median_signed_late_window_change_percent=np.median(drift)))
    write_csv("collection_condition_summary.csv", result)
    return data, result


def contrast_table(data):
    # These are differences of independent cell means. The shared linear group
    # is used once in each contrast involving it.
    contrasts = (
        ("4 vs 1 branch points, averaged over arm lengths", (-0.5, -0.5, 0.5, 0.5, 0)),
        ("24 vs 8 beads per arm, averaged over branch counts", (-0.5, 0.5, -0.5, 0.5, 0)),
        ("arm-length effect at 4 branches minus at 1 branch", (1, -1, -1, 1, 0)),
        ("4 vs 1 branch points at 8 beads/arm", (-1, 0, 1, 0, 0)),
        ("4 vs 1 branch points at 24 beads/arm", (0, -1, 0, 1, 0)),
        ("24 vs 8 beads/arm at 1 branch", (-1, 1, 0, 0, 0)),
        ("24 vs 8 beads/arm at 4 branches", (0, 0, -1, 1, 0)),
        ("4 branches with 24-bead arms vs linear", (0, 0, 0, 1, -1)),
    )
    out = []
    for aim in ("aim1", "aim2"):
        groups = np.array([data[cell_id(aim, *factors)] for factors in FACTORS] + [data["linear"]])
        n = groups.shape[1]
        means = groups.mean(axis=1)
        for label, w in contrasts:
            weights = np.array(w)
            estimate = np.dot(weights, means)
            variances = weights**2 * groups.var(axis=1, ddof=1) / n
            degrees = variances.sum()**2 / np.sum(variances**2 / (n - 1))
            half = t.ppf(0.975, degrees) * np.sqrt(variances.sum())
            out.append(dict(aim=aim, contrast=label, difference_Pa_s=estimate,
                            CI95_low_Pa_s=estimate-half, CI95_high_Pa_s=estimate+half))
    write_csv("collection_factorial_contrasts.csv", out)


def control_table(startup):
    comparisons = [
        (f"Linear earlier start, replica {pair['replica']}", pair)
        for pair in sorted(startup["linear_earlier_vs_midpoint"], key=lambda row: row["replica"])
    ]
    comparisons.extend([
        ("Aim 1 preparation at 32 chains", startup["aim1_preparation_at_32_chains"]),
        ("Aim 1 256 vs 32 chains with matched preparation", startup["aim1_size_with_matched_preparation"]),
    ])
    out = []
    for label, comparison in comparisons:
        row = {"diagnostic": label}
        for window in ("early", "late"):
            values = comparison["relative_changes"][window]
            for style in ("raw", "corrected"):
                row[f"{window}_{style}_change_percent"] = 100 * values[style]
        out.append(row)
    write_csv("collection_startup_controls.csv", out)


def plot_collection(rows, curves):
    edges = np.linspace(0, 5, 51)
    centers = (edges[:-1] + edges[1:]) / 2
    bins = defaultdict(list)
    for row in rows:
        strain, eta = curves[row["key"]]
        counts, _ = np.histogram(strain, bins=edges)
        sums, _ = np.histogram(strain, bins=edges, weights=eta)
        if np.any(counts == 0):
            raise ValueError(f"Missing curve bins in {row['key']}")
        bins[row["cell"]].append(sums / counts)

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.3), sharex=True, sharey=True)
    for ax, aim, title in zip(axes, ("aim1", "aim2"),
                              ("Aim 1 · fixed total chain size", "Aim 2 · fixed backbone length")):
        ax.axvspan(4.5, 5, color="0.90", alpha=0.7, zorder=0)
        ax.set_axisbelow(True)
        ax.grid(True, alpha=0.20)
        for i, ((branches, arm), (color, style, marker, label)) in enumerate(STYLE.items()):
            series = np.array(bins[cell_id(aim, branches, arm)])
            mean, sd = series.mean(axis=0), series.std(axis=0, ddof=1)
            ax.fill_between(centers, mean - sd, mean + sd, color=color, alpha=0.09,
                            zorder=1, linewidth=0)
            ax.plot(centers, mean, color=color, linestyle=style, alpha=0.5, linewidth=1.5, zorder=2)
            points = slice(i + 1, None, 7)
            ax.scatter(centers[points], mean[points], c=color, marker=marker, s=21,
                       edgecolors="black", linewidths=0.7, label=label, zorder=3)
        ax.set_xlim(0, 5)
        ax.set_xlabel(r"Hencky strain, $\epsilon_H$")
        ax.set_title(title, loc="left", fontsize=13)
    axes[0].set_ylabel(r"Apparent extensional viscosity, $\eta_E^+$ (Pa·s)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.99),
               ncol=5, frameon=True, fontsize=10)
    fig.subplots_adjust(left=0.080, right=0.981, top=0.84, bottom=0.13, wspace=0.11)
    fig.savefig(RESULTS / "collection_viscosity_vs_hencky_strain.png", dpi=200)
    fig.savefig(RESULTS / "collection_viscosity_vs_hencky_strain.pdf")
    plt.close(fig)


def main():
    rows, startup, curves = load_data()
    means, summary = summarize(rows)
    contrast_table(means)
    control_table(startup)
    plot_collection(rows, curves)
    count = sum(row["runs_within_5_percent_between_late_windows"] for row in summary)
    print(f"Verified 42 raw histories, including all 27 comparison runs. {count}/27 changed by at most 5% between the two late windows.")


if __name__ == "__main__":
    main()
