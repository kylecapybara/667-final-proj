#!/usr/bin/env python3
"""Plot the completed CG4 UEF suite for visual review."""

from __future__ import annotations

import csv
import math
import re
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


ROOT = Path(__file__).resolve().parent
PLOT_DIR = ROOT / "figures"
BIN_WIDTH = 0.05

SIZE_STYLE = {
    64: {"color": "C0", "marker": "o"},
    96: {"color": "C1", "marker": "s"},
    128: {"color": "C2", "marker": "^"},
}
BRANCH_COLOR = {1: "C0", 2: "C1", 3: "C2", 4: "C3"}
ARM_MARKER = {8: "o", 24: "s"}
RATE_LABELS = {
    5e-7: r"$5.0\times10^{-7}$ fs$^{-1}$",
    1.48817572082e-6: r"$1.488\times10^{-6}$ fs$^{-1}$",
    5e-6: r"$5.0\times10^{-6}$ fs$^{-1}$",
}


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def read_cases():
    return {row["case_id"]: row for row in read_csv(ROOT / "case_table.csv")}


def read_timeseries(case_id):
    path = ROOT / "runs" / case_id / "viscosity_timeseries.csv"
    rows = read_csv(path)
    return [
        {
            "strain": float(row["hencky_strain"]),
            "temperature": float(row["temperature_K"]),
            "eta": float(row["eta_Pa_s"]),
        }
        for row in rows
    ]


def binned(rows, key):
    buckets = defaultdict(list)
    max_bin = int(5.0 / BIN_WIDTH) - 1
    for row in rows:
        index = min(max(int(row["strain"] / BIN_WIDTH), 0), max_bin)
        buckets[index].append(row)
    result = []
    for index in sorted(buckets):
        values = buckets[index]
        result.append(
            (
                sum(row["strain"] for row in values) / len(values),
                sum(row[key] for row in values) / len(values),
            )
        )
    return result


def save_figure(fig, stem):
    PLOT_DIR.mkdir(exist_ok=True)
    png = PLOT_DIR / f"{stem}.png"
    pdf = PLOT_DIR / f"{stem}.pdf"
    fig.savefig(png, dpi=220, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {png}")
    print(f"Wrote {pdf}")


def base_style():
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.labelsize": 10,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8,
            "lines.linewidth": 1.3,
            "savefig.facecolor": "white",
        }
    )


def plot_candidate_viscosity(cases):
    candidate_ids = [
        "size064_mid1p488e-6_e5",
        "size096_mid1p488e-6_e5",
        "size128_mid1p488e-6_e5",
        "size128_high5e-6_e5",
    ]
    summary = {row["case_id"]: row for row in read_csv(ROOT / "suite_summary.csv")}
    fig, axes = plt.subplots(2, 2, figsize=(7.1, 5.6), sharex=True, sharey=True)
    axes = axes.ravel()
    for ax, case_id in zip(axes, candidate_ids):
        meta = cases[case_id]
        rows = read_timeseries(case_id)
        strain = [row["strain"] for row in rows]
        eta = [row["eta"] for row in rows]
        ax.plot(strain[::20], eta[::20], color="0.55", alpha=0.32, linewidth=0.7, zorder=1)
        bins = binned(rows, "eta")
        bx, by = zip(*bins)
        ax.plot(bx, by, color="C1", alpha=0.72, linewidth=1.0, zorder=2)
        ax.plot(
            bx,
            by,
            color="C1",
            marker="s",
            linestyle="none",
            markersize=4.0,
            markeredgecolor="black",
            markeredgewidth=0.5,
            zorder=3,
            label="0.05-strain mean",
        )
        final = [row["eta"] for row in rows if 4.5 <= row["strain"] <= 5.0]
        mean_eta = sum(final) / len(final)
        s = summary[case_id]
        drift = float(s["final_window_linear_drift_pct_4p5_to5"])
        temp = float(s["final_window_mean_temperature_K"])
        ax.axvspan(4.5, 5.0, color="0.8", alpha=0.25, zorder=0)
        ax.hlines(mean_eta, 4.5, 5.0, color="black", linestyle="--", linewidth=1.0, zorder=4)
        rate = float(meta["rate_fs-1"])
        nchain = int(re.match(r"size(\d+)", case_id).group(1))
        ax.text(
            0.035,
            0.96,
            f"N={nchain}, rate={rate:.4g} fs$^{{-1}}$\n"
            f"$\\bar{{\\eta}}_{{4.5-5}}$={mean_eta:.4f} Pa s, drift={drift:.2f}%\n"
            f"mean T={temp:.2f} K",
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=7.4,
            bbox={"facecolor": "white", "edgecolor": "0.8", "alpha": 0.9, "boxstyle": "round,pad=0.25"},
        )
        ax.set_xlim(0, 5.05)
        ax.set_ylim(0, 0.125)
        ax.grid(True, alpha=0.2, zorder=0)
    axes[0].plot([], [], color="0.55", alpha=0.6, linewidth=0.8, label="raw samples (thinned)")
    axes[0].plot([], [], color="black", linestyle="--", linewidth=1.0, label="mean, strain 4.5–5.0")
    axes[0].legend(frameon=True, loc="lower right", fontsize=7)
    for ax in axes[2:]:
        ax.set_xlabel("Hencky strain, $\\epsilon_H$ (axial z)")
    for ax in axes[::2]:
        ax.set_ylabel("Baseline-corrected $\\eta_E$ (Pa s)")
    fig.tight_layout()
    save_figure(fig, "candidate_viscosity_traces")


def plot_candidate_temperature(cases):
    candidate_ids = [
        "size064_mid1p488e-6_e5",
        "size096_mid1p488e-6_e5",
        "size128_mid1p488e-6_e5",
        "size128_high5e-6_e5",
    ]
    fig, axes = plt.subplots(2, 2, figsize=(7.1, 5.6), sharex=True, sharey=True)
    axes = axes.ravel()
    for ax, case_id in zip(axes, candidate_ids):
        rows = read_timeseries(case_id)
        strain = [row["strain"] for row in rows]
        temp = [row["temperature"] for row in rows]
        ax.plot(strain[::20], temp[::20], color="0.55", alpha=0.32, linewidth=0.7, zorder=1)
        bins = binned(rows, "temperature")
        bx, by = zip(*bins)
        ax.plot(bx, by, color="C1", alpha=0.72, linewidth=1.0, zorder=2)
        ax.plot(
            bx,
            by,
            color="C1",
            marker="s",
            linestyle="none",
            markersize=4.0,
            markeredgecolor="black",
            markeredgewidth=0.5,
            zorder=3,
            label="0.05-strain mean",
        )
        final = [row["temperature"] for row in rows if 4.5 <= row["strain"] <= 5.0]
        mean_temp = sum(final) / len(final)
        rate = float(cases[case_id]["rate_fs-1"])
        nchain = int(re.match(r"size(\d+)", case_id).group(1))
        ax.axvspan(4.5, 5.0, color="0.8", alpha=0.25, zorder=0)
        ax.axhline(500.0, color="black", linestyle="--", linewidth=1.0, zorder=2)
        ax.text(
            0.035,
            0.96,
            f"N={nchain}, rate={rate:.4g} fs$^{{-1}}$\nmean T$_{{4.5-5}}$={mean_temp:.2f} K",
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=7.8,
            bbox={"facecolor": "white", "edgecolor": "0.8", "alpha": 0.9, "boxstyle": "round,pad=0.25"},
        )
        ax.set_xlim(0, 5.05)
        ax.set_ylim(480, 520)
        ax.grid(True, alpha=0.2, zorder=0)
    axes[0].plot([], [], color="0.55", alpha=0.6, linewidth=0.8, label="raw samples (thinned)")
    axes[0].plot([], [], color="black", linestyle="--", linewidth=1.0, label="500 K target")
    axes[0].legend(frameon=True, loc="lower right", fontsize=7)
    for ax in axes[2:]:
        ax.set_xlabel("Hencky strain, $\\epsilon_H$ (axial z)")
    for ax in axes[::2]:
        ax.set_ylabel("Flow-frame temperature (K)")
    fig.tight_layout()
    save_figure(fig, "candidate_temperature_traces")


def plot_size_rate_matrix(cases):
    rates = sorted({float(row["rate_fs-1"]) for row in cases.values() if row["case_id"].startswith("size")})
    fig, axes = plt.subplots(1, 3, figsize=(8.7, 3.5), sharex=True, sharey=True)
    for ax, rate in zip(axes, rates):
        selected = [
            (case_id, meta)
            for case_id, meta in cases.items()
            if case_id.startswith("size") and math.isclose(float(meta["rate_fs-1"]), rate, rel_tol=1e-6)
        ]
        for case_id, meta in sorted(selected, key=lambda pair: int(re.match(r"size(\d+)", pair[0]).group(1))):
            rows = read_timeseries(case_id)
            bins = binned(rows, "eta")
            bx, by = zip(*bins)
            nchain = int(re.match(r"size(\d+)", case_id).group(1))
            style = SIZE_STYLE[nchain]
            ax.plot(
                bx,
                by,
                color=style["color"],
                marker=style["marker"],
                markersize=3.0,
                markeredgecolor="black",
                markeredgewidth=0.35,
                linewidth=1.1,
                label=f"N={nchain}",
                zorder=3,
            )
        if rate > 1e-6:
            ax.axvspan(4.5, 5.0, color="0.85", alpha=0.35, zorder=0)
        ax.text(0.04, 0.96, RATE_LABELS.get(rate, f"{rate:g} fs$^{{-1}}$"), transform=ax.transAxes, va="top")
        ax.set_xlim(0, 5.05)
        ax.set_ylim(-0.02, 0.15)
        ax.grid(True, alpha=0.2, zorder=0)
        ax.legend(frameon=True, loc="upper right", fontsize=7)
    for ax in axes:
        ax.set_xlabel("Hencky strain, $\\epsilon_H$ (axial z)")
    axes[0].set_ylabel("Baseline-corrected $\\eta_E$ (Pa s)")
    fig.tight_layout()
    save_figure(fig, "size_rate_viscosity_matrix")


def plot_architecture_diagnostics(cases):
    fig, ax = plt.subplots(figsize=(6.7, 4.25))
    for case_id, meta in cases.items():
        if meta["role"] != "architecture-diagnostic" and meta["method"] != "SLLOD-control":
            continue
        rows = read_timeseries(case_id)
        bins = binned(rows, "eta")
        bx, by = zip(*bins)
        if meta["method"] == "SLLOD-control":
            ax.plot(bx, by, color="black", linestyle="--", marker="D", markersize=3, linewidth=1.2, label="SLLOD control", zorder=4)
            continue
        branch = int(re.search(r"b(\d+)", case_id).group(1))
        arm = int(re.search(r"a(\d+)", case_id).group(1))
        ax.plot(
            bx,
            by,
            color=BRANCH_COLOR[branch],
            marker=ARM_MARKER[arm],
            markersize=3.2,
            markeredgecolor="black",
            markeredgewidth=0.35,
            linewidth=1.0,
            label=f"B{branch}, arm {arm}",
            zorder=3,
        )
    ax.set_xlim(0, 1.55)
    ax.set_xlabel("Hencky strain, $\\epsilon_H$ (axial z)")
    ax.set_ylabel("Baseline-corrected $\\eta_E$ (Pa s)")
    ax.grid(True, alpha=0.2, zorder=0)
    ax.legend(frameon=True, loc="upper left", ncol=2, fontsize=7)
    fig.tight_layout()
    save_figure(fig, "architecture_and_method_diagnostics")


def plot_flowframe_cell_screen():
    rows = read_csv(ROOT / "candidate_flowframe_structure_screen.csv")
    fig, ax = plt.subplots(figsize=(6.7, 5.3))
    terminal_label_offsets = {
        "size064_mid1p488e-6_e5": (-78, -20),
        "size096_mid1p488e-6_e5": (8, -18),
        "size128_mid1p488e-6_e5": (8, -42),
        "size128_high5e-6_e5": (8, 4),
    }
    cases = [
        ("size064_mid1p488e-6_e5", 64, "middle", "o"),
        ("size096_mid1p488e-6_e5", 96, "middle", "o"),
        ("size128_mid1p488e-6_e5", 128, "middle", "o"),
        ("size128_high5e-6_e5", 128, "high", "^"),
    ]
    for case_id, nchain, rate_name, marker in cases:
        case_rows = [row for row in rows if row["case_id"] == case_id]
        color = SIZE_STYLE[nchain]["color"]
        for row in case_rows:
            terminal = int(row["step"]) > 0
            x = float(row["shortest_lattice_vector_A"])
            y = float(row["median_span_along_shortest_vector_A"])
            ax.scatter(
                [x],
                [y],
                marker=marker,
                s=55 if terminal else 44,
                facecolors=color if terminal else "none",
                edgecolors="black" if terminal else color,
                linewidths=0.9,
                zorder=3,
            )
            if terminal:
                pct = 100 * float(row["fraction_chains_span_over_shortest_lattice_vector"])
                ax.annotate(
                    f"N={nchain}, {pct:.0f}%",
                    (x, y),
                    xytext=terminal_label_offsets[case_id],
                    textcoords="offset points",
                    fontsize=7.1,
                    arrowprops={"arrowstyle": "-", "color": "0.35", "linewidth": 0.65},
                )

    line_x = [0, 400]
    ax.plot(line_x, line_x, color="0.35", linestyle="--", linewidth=1.0, label="span = cell translation", zorder=1)
    case_handles = [
        Line2D([], [], color=SIZE_STYLE[n]["color"], marker=marker, linestyle="none", markeredgecolor="black", label=label)
        for n, marker, label in [(64, "o", "64 chains"), (96, "o", "96 chains"), (128, "o", "128 chains, middle rate"), (128, "^", "128 chains, high rate")]
    ]
    stage_handles = [
        Line2D([], [], color="0.25", marker="o", markerfacecolor="none", linestyle="none", label="start"),
        Line2D([], [], color="0.25", marker="o", markerfacecolor="0.25", linestyle="none", label="near terminal strain"),
    ]
    first_legend = ax.legend(handles=case_handles, frameon=True, loc="upper left", fontsize=7.5, title="Candidate", title_fontsize=7.5)
    ax.add_artist(first_legend)
    ax.legend(handles=stage_handles, frameon=True, loc="lower right", fontsize=7.5, title="Snapshot", title_fontsize=7.5)
    ax.set_xlim(0, 400)
    ax.set_ylim(0, 400)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Shortest periodic lattice translation (Å)")
    ax.set_ylabel("Median chain span projected along that vector (Å)")
    ax.grid(True, alpha=0.2, zorder=0)
    fig.tight_layout()
    save_figure(fig, "flowframe_chain_cell_screen")


def main():
    base_style()
    cases = read_cases()
    plot_candidate_viscosity(cases)
    plot_candidate_temperature(cases)
    plot_size_rate_matrix(cases)
    plot_architecture_diagnostics(cases)
    plot_flowframe_cell_screen()


if __name__ == "__main__":
    main()
