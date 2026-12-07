#!/usr/bin/env python3
"""Analyze completed CG4 UEF validation jobs and make review figures."""

from __future__ import annotations

import csv
import math
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D


ROOT = Path(__file__).resolve().parents[1]
ANALYSIS = ROOT / "analysis"
RAW = ANALYSIS / "raw" / "runs"
PREVIOUS = ROOT.parent / "cg4_uef_validation_suite_20261101"
FIGURES = ANALYSIS / "figures"
DT_FS = 20.0
ATM_FS_TO_PA_S = 1.01325e-10
BIN_WIDTH = 0.1
WINDOWS = ((3.5, 4.0), (4.0, 4.5), (4.5, 5.0))

RATE_LABELS = {"low": r"$5.0\times10^{-7}$ fs$^{-1}$", "mid": r"$1.488\times10^{-6}$ fs$^{-1}$", "high": r"$5.0\times10^{-6}$ fs$^{-1}$"}
RATE_COLORS = {"low": "C0", "mid": "C1", "high": "C2"}
SIZE_MARKERS = {64: "o", 96: "s", 128: "^", 512: "D"}
SIZE_COLORS = {64: "C0", 96: "C1", 128: "C2"}

EXTENSIONS = {
    "n064_mid_extend_to6": ("size064_mid1p488e-6_e5", 64, "mid"),
    "n096_mid_extend_to6": ("size096_mid1p488e-6_e5", 96, "mid"),
    "n128_mid_extend_to6": ("size128_mid1p488e-6_e5", 128, "mid"),
    "n128_high_extend_to6": ("size128_high5e-6_e5", 128, "high"),
}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def read_ave_time(path: Path) -> np.ndarray:
    data = np.loadtxt(path, comments="#", ndmin=2)
    if data.shape[1] < 5:
        raise ValueError(f"Expected timestep, temperature, and pressure tensor in {path}")
    return data


def tensile_extensional_stress(rows: np.ndarray) -> np.ndarray:
    # LAMMPS pressure is positive in compression; the z-axis tensile stress
    # difference is the negative of the pressure difference.
    pxx, pyy, pzz = rows[:, 2], rows[:, 3], rows[:, 4]
    return -(pzz - 0.5 * (pxx + pyy))


def baseline_deviatoric(path: Path) -> float:
    return float(np.mean(tensile_extensional_stress(read_ave_time(path))))


def binned(rows: list[dict[str, float]], key: str) -> dict[int, dict[str, float]]:
    buckets: dict[int, list[dict[str, float]]] = defaultdict(list)
    for row in rows:
        index = min(max(int(math.floor(row["strain"] / BIN_WIDTH)), 0), 59)
        buckets[index].append(row)
    result = {}
    for index, values in buckets.items():
        result[index] = {
            "strain": float(np.mean([x["strain"] for x in values])),
            key: float(np.mean([x[key] for x in values])),
            "temperature": float(np.mean([x["temperature"] for x in values])),
        }
    return result


def mean_in_window(rows: list[dict[str, float]], key: str, lo: float, hi: float) -> float:
    selected = [row[key] for row in rows if lo <= row["strain"] < hi]
    return float(np.mean(selected)) if selected else math.nan


def drift_pct(rows: list[dict[str, float]], key: str, lo: float, hi: float) -> float:
    selected = [row for row in rows if lo <= row["strain"] < hi]
    bins = binned(selected, key)
    if len(bins) < 3:
        return math.nan
    x = np.array([bins[i]["strain"] for i in sorted(bins)])
    y = np.array([bins[i][key] for i in sorted(bins)])
    avg = float(np.mean(y))
    if not np.isfinite(avg) or abs(avg) < 1e-14:
        return math.nan
    slope = float(np.polyfit(x, y, 1)[0])
    return 100.0 * abs(slope * (hi - lo)) / abs(avg)


def make_binned_output(records: list[dict[str, object]]) -> dict[str, dict[int, dict[str, float]]]:
    by_group: dict[str, list[dict[int, dict[str, float]]]] = defaultdict(list)
    out_rows = []
    for record in records:
        per_bin = binned(record["trajectory"], "eta")  # type: ignore[arg-type]
        record["binned"] = per_bin
        by_group[str(record["group"])].append(per_bin)
        for index, value in sorted(per_bin.items()):
            out_rows.append({
                "case_id": record["case_id"], "group": record["group"], "chains": record["chains"],
                "rate_label": record["rate_label"], "bin_index": index, "mean_strain": value["strain"],
                "mean_eta_Pa_s": value["eta"], "mean_temperature_K": value["temperature"],
            })
    with (ANALYSIS / "binned_timeseries.csv").open("w", newline="") as stream:
        fields = list(out_rows[0])
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(out_rows)

    aggregate = {}
    for group, run_bins in by_group.items():
        indices = sorted(set.intersection(*(set(x) for x in run_bins)))
        aggregate[group] = {}
        for index in indices:
            eta = np.array([run[index]["eta"] for run in run_bins])
            temp = np.array([run[index]["temperature"] for run in run_bins])
            strain = np.array([run[index]["strain"] for run in run_bins])
            aggregate[group][index] = {
                "strain": float(strain.mean()), "eta_mean": float(eta.mean()),
                "eta_sd": float(eta.std(ddof=1)) if len(eta) > 1 else 0.0,
                "temp_mean": float(temp.mean()), "temp_sd": float(temp.std(ddof=1)) if len(temp) > 1 else 0.0,
                "n": len(eta),
            }
    return aggregate


def plot_fresh_viscosity(aggregate: dict[str, dict[int, dict[str, float]]], groups: dict[str, dict[str, object]]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.3), sharey=True)
    for ax, chains in zip(axes, (128, 512)):
        ax.axvspan(4.5, 5.0, color="0.85", alpha=0.4, zorder=0)
        for rate_label in ("low", "mid", "high"):
            group = f"N{chains}_{rate_label}"
            if group not in aggregate:
                continue
            rows = aggregate[group]
            ordered = [rows[i] for i in sorted(rows)]
            x = np.array([r["strain"] for r in ordered])
            y = np.array([r["eta_mean"] for r in ordered])
            sd = np.array([r["eta_sd"] for r in ordered])
            color = RATE_COLORS[rate_label]
            n = int(groups[group]["n"])
            ax.fill_between(x, y - sd, y + sd, color=color, alpha=0.16, linewidth=0, zorder=1)
            ax.plot(x, y, color=color, alpha=0.65, linewidth=1.2, zorder=2)
            ax.plot(x[::5], y[::5], color=color, linestyle="none", marker=SIZE_MARKERS[chains],
                    markeredgecolor="black", markeredgewidth=0.55, markersize=4.0,
                    label=f"{rate_label}, n={n}", zorder=3)
        ax.set_xlim(0, 5.05)
        ax.set_xlabel("Axial Hencky strain, $\\epsilon_H$")
        ax.set_title(f"N = {chains} chains")
        ax.grid(True, alpha=0.2, zorder=0)
        ax.legend(frameon=True, loc="best", fontsize=8)
    axes[0].set_ylabel("Baseline-corrected extensional viscosity (Pa s)")
    fig.tight_layout()
    save_figure(fig, "fresh_replicas_viscosity")


def plot_temperature(aggregate: dict[str, dict[int, dict[str, float]]]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.0), sharey=True)
    for ax, chains in zip(axes, (128, 512)):
        ax.axhspan(495, 505, color="0.85", alpha=0.35, zorder=0)
        ax.axhline(500, color="black", linestyle="--", linewidth=1.0, label="500 K target", zorder=2)
        for rate_label in ("low", "mid", "high"):
            group = f"N{chains}_{rate_label}"
            if group not in aggregate:
                continue
            rows = aggregate[group]
            ordered = [rows[i] for i in sorted(rows)]
            x = np.array([r["strain"] for r in ordered])
            y = np.array([r["temp_mean"] for r in ordered])
            sd = np.array([r["temp_sd"] for r in ordered])
            color = RATE_COLORS[rate_label]
            ax.fill_between(x, y - sd, y + sd, color=color, alpha=0.16, linewidth=0, zorder=1)
            ax.plot(x, y, color=color, alpha=0.65, linewidth=1.2, zorder=2)
            ax.plot(x[::5], y[::5], color=color, linestyle="none", marker=SIZE_MARKERS[chains],
                    markeredgecolor="black", markeredgewidth=0.55, markersize=4.0,
                    label=RATE_LABELS[rate_label], zorder=3)
        ax.set_xlim(0, 5.05)
        ax.set_xlabel("Axial Hencky strain, $\\epsilon_H$")
        ax.set_title(f"N = {chains} chains")
        ax.grid(True, alpha=0.2, zorder=0)
        ax.legend(frameon=True, loc="best", fontsize=7.5)
    axes[0].set_ylabel("Flow-frame temperature (K)")
    fig.tight_layout()
    save_figure(fig, "fresh_replicas_temperature")


def plot_terminal_comparison(run_rows: list[dict[str, object]]) -> None:
    rates = ("low", "mid", "high")
    positions = {rate: i for i, rate in enumerate(rates)}
    fig, ax = plt.subplots(figsize=(7.4, 4.5))
    for rate in rates:
        for chains, offset in ((128, -0.12), (512, 0.12)):
            selected = [r for r in run_rows if r["rate_label"] == rate and r["chains"] == chains]
            if not selected:
                continue
            vals = np.array([r["eta_4p5_5_Pa_s"] for r in selected], dtype=float)
            jitter = np.linspace(-0.045, 0.045, len(vals)) if len(vals) > 1 else np.array([0.0])
            x0 = positions[rate] + offset
            color = RATE_COLORS[rate]
            marker = SIZE_MARKERS[chains]
            ax.scatter(x0 + jitter, vals, color=color, marker=marker, edgecolors="black", linewidths=0.7,
                       s=34, alpha=0.88, zorder=3)
            ax.errorbar(x0, vals.mean(), yerr=vals.std(ddof=1) if len(vals) > 1 else 0,
                        color=color, marker=marker, markeredgecolor="black", markeredgewidth=0.8,
                        markersize=7, capsize=3, linewidth=1.2, zorder=4)
    ax.set_xticks(list(positions.values()), ["Low\n$5.0\\times10^{-7}$", "Middle\n$1.488\\times10^{-6}$", "High\n$5.0\\times10^{-6}$"])
    ax.set_xlabel("Axial Hencky strain rate (fs$^{-1}$)")
    ax.set_ylabel("Mean extensional viscosity, strain 4.5–5.0 (Pa s)")
    ax.grid(True, axis="y", alpha=0.2, zorder=0)
    condition_handles = []
    for rate in rates:
        for chains in (128, 512):
            if any(r["rate_label"] == rate and r["chains"] == chains for r in run_rows):
                condition_handles.append(Line2D([0], [0], color=RATE_COLORS[rate], marker=SIZE_MARKERS[chains],
                                                markeredgecolor="black", linestyle="none",
                                                label=f"N={chains}, {rate} rate"))
    ax.legend(handles=condition_handles, frameon=True, loc="upper right", fontsize=7.6)
    fig.tight_layout()
    save_figure(fig, "terminal_viscosity_comparison")


def load_previous_candidate(case_id: str) -> list[dict[str, float]]:
    path = PREVIOUS / "runs" / case_id / "viscosity_timeseries.csv"
    result = []
    for row in read_csv(path):
        result.append({"strain": float(row["hencky_strain"]), "eta": float(row["eta_Pa_s"]),
                       "temperature": float(row["temperature_K"])})
    return result


def extension_records() -> tuple[dict[str, list[dict[str, float]]], list[dict[str, object]]]:
    records = {}
    summaries = []
    for case_id, (old_id, chains, rate_label) in EXTENSIONS.items():
        rate = {"mid": 1.48817572082e-6, "high": 5.0e-6}[rate_label]
        path = RAW / case_id / "flow_stress_extension.dat"
        source = read_ave_time(path)
        base = baseline_deviatoric(PREVIOUS / "runs" / old_id / "baseline_stress.dat")
        strain = 5.0 + (source[:, 0] - source[0, 0]) * DT_FS * rate
        tensile = tensile_extensional_stress(source)
        eta = (tensile - base) / rate * ATM_FS_TO_PA_S
        trajectory = [{"strain": float(e), "eta": float(v), "temperature": float(t)}
                      for e, v, t in zip(strain, eta, source[:, 1])]
        records[case_id] = trajectory
        old_trace = load_previous_candidate(old_id)
        summaries.append({
            "case_id": case_id, "prior_candidate": old_id, "chains": chains, "rate_label": rate_label,
            "extension_first_strain": trajectory[0]["strain"], "extension_last_strain": trajectory[-1]["strain"],
            "eta_4p5_5_prior_Pa_s": mean_in_window(old_trace, "eta", 4.5, 5.0),
            "eta_5p0_5p5_Pa_s": mean_in_window(trajectory, "eta", 5.0, 5.5),
            "eta_5p5_6p0_Pa_s": mean_in_window(trajectory, "eta", 5.5, 6.0),
            "drift_5p5_6p0_pct": drift_pct(trajectory, "eta", 5.5, 6.0),
            "temperature_5p5_6p0_K": mean_in_window(trajectory, "temperature", 5.5, 6.0),
        })
    return records, summaries


def plot_extensions(aggregate: dict[str, dict[int, dict[str, float]]], extension: dict[str, list[dict[str, float]]]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.35), sharey=True)
    plot_configs = [
        (axes[0], "mid", [("size064_mid1p488e-6_e5", 64, "n064_mid_extend_to6"),
                           ("size096_mid1p488e-6_e5", 96, "n096_mid_extend_to6"),
                           ("size128_mid1p488e-6_e5", 128, "n128_mid_extend_to6")]),
        (axes[1], "high", [("size128_high5e-6_e5", 128, "n128_high_extend_to6")]),
    ]
    for ax, rate, candidates in plot_configs:
        for old_id, chains, extension_id in candidates:
            old = load_previous_candidate(old_id)
            old = [r for r in old if 4.0 <= r["strain"] <= 5.0]
            old_binned = binned(old, "eta")
            vals = [old_binned[i] for i in sorted(old_binned)]
            x = np.array([r["strain"] for r in vals])
            y = np.array([r["eta"] for r in vals])
            color = SIZE_COLORS[chains]
            ax.plot(x, y, color=color, linestyle="--", linewidth=1.0, alpha=0.65, zorder=2)
            ax.plot(x[::2], y[::2], color=color, marker=SIZE_MARKERS[chains], linestyle="none",
                    markersize=3.5, markeredgecolor="black", markeredgewidth=0.5,
                    label=f"N={chains}, prior run", zorder=3)
            ext = extension[extension_id]
            ext_binned = binned(ext, "eta")
            ext_points = [ext_binned[i] for i in sorted(ext_binned)]
            ex = np.array([r["strain"] for r in ext_points])
            ey = np.array([r["eta"] for r in ext_points])
            ax.plot(ex, ey, color=color, alpha=0.65, linewidth=1.2, zorder=2)
            ax.plot(ex, ey, color=color,
                    marker=SIZE_MARKERS[chains], linestyle="none", markersize=4.2,
                    markeredgecolor="black", markeredgewidth=0.6,
                    label=f"N={chains}, continued to 6", zorder=3)
        group = f"N128_{rate}"
        if group in aggregate:
            rows = [r for _, r in sorted(aggregate[group].items()) if r["strain"] >= 4.0]
            x = np.array([r["strain"] for r in rows])
            y = np.array([r["eta_mean"] for r in rows])
            sd = np.array([r["eta_sd"] for r in rows])
            ax.fill_between(x, y - sd, y + sd, color="0.45", alpha=0.13, linewidth=0, zorder=0)
            ax.plot(x, y, color="0.35", linestyle=":", linewidth=1.3, label="N=128 fresh replicas, mean ± SD", zorder=1)
        ax.axvline(5.0, color="black", linestyle=":", linewidth=1.0, label="extension starts at 5")
        ax.set_xlim(4.0, 6.02)
        ax.set_xlabel("Axial Hencky strain, $\\epsilon_H$")
        ax.set_title(f"{rate.capitalize()} rate")
        ax.grid(True, alpha=0.2, zorder=0)
        ax.legend(frameon=True, loc="best", fontsize=7)
    axes[0].set_ylabel("Baseline-corrected extensional viscosity (Pa s)")
    fig.tight_layout()
    save_figure(fig, "strain5_to6_extensions")


def save_figure(fig: plt.Figure, stem: str) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{stem}.png", dpi=220, bbox_inches="tight", facecolor="white")
    fig.savefig(FIGURES / f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    plt.rcParams.update({"font.size": 9, "axes.labelsize": 10, "legend.fontsize": 8,
                         "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "savefig.facecolor": "white"})
    cases = read_csv(ROOT / "case_table.csv")
    records = []
    by_group: dict[str, list[dict[str, object]]] = defaultdict(list)
    for case in cases:
        case_id = case["case_id"]
        if case["kind"] != "production":
            continue
        rate_label = case_id.split("_")[1]
        chains = int(case["chains"])
        rate = float(case["rate"])
        case_dir = RAW / case_id
        flow = read_ave_time(case_dir / "flow_stress.dat")
        baseline = baseline_deviatoric(case_dir / "baseline_stress.dat")
        strain = rate * DT_FS * flow[:, 0]
        stress = tensile_extensional_stress(flow)
        eta = (stress - baseline) / rate * ATM_FS_TO_PA_S
        trajectory = [{"strain": float(e), "eta": float(v), "temperature": float(t),
                       "stress": float(s), "step": float(step)}
                      for e, v, t, s, step in zip(strain, eta, flow[:, 1], stress, flow[:, 0])]
        group = f"N{chains}_{rate_label}"
        record = {"case_id": case_id, "group": group, "chains": chains, "rate_label": rate_label,
                  "rate": rate, "baseline_stress_atm": baseline, "trajectory": trajectory}
        records.append(record)
        by_group[group].append(record)

    aggregate = make_binned_output(records)
    run_summary = []
    window_summary = []
    equilibration_summary = []
    group_summary = []
    for record in records:
        trajectory = record["trajectory"]
        eq = read_ave_time(RAW / str(record["case_id"]) / "equilibration_stress.dat")
        late_eq = eq[eq[:, 0] >= 0.8 * eq[-1, 0]]
        late_time_ns = late_eq[:, 0] * DT_FS / 1.0e6
        late_temp = late_eq[:, 1]
        temp_slope = float(np.polyfit(late_time_ns, late_temp, 1)[0]) if len(late_eq) >= 2 else math.nan
        equilibration_summary.append({
            "case_id": record["case_id"], "group": record["group"], "chains": record["chains"],
            "late_window_start_step": float(late_eq[0, 0]), "late_temperature_mean_K": float(late_temp.mean()),
            "late_temperature_sd_K": float(late_temp.std(ddof=1)), "late_temperature_min_K": float(late_temp.min()),
            "late_temperature_max_K": float(late_temp.max()), "late_temperature_slope_K_per_ns": temp_slope,
            "late_mean_Pxx_atm": float(late_eq[:, 2].mean()), "late_mean_Pyy_atm": float(late_eq[:, 3].mean()),
            "late_mean_Pzz_atm": float(late_eq[:, 4].mean()),
        })
        final_eta = mean_in_window(trajectory, "eta", 4.5, 5.0)
        final_temp = mean_in_window(trajectory, "temperature", 4.5, 5.0)
        drift = drift_pct(trajectory, "eta", 4.5, 5.0)
        run_summary.append({
            "case_id": record["case_id"], "group": record["group"], "chains": record["chains"],
            "rate_label": record["rate_label"], "rate_fs-1": record["rate"],
            "baseline_extensional_stress_atm": record["baseline_stress_atm"],
            "max_strain": max(row["strain"] for row in trajectory),
            "eta_4p5_5_Pa_s": final_eta, "temperature_4p5_5_K": final_temp,
            "drift_4p5_5_pct": drift, "drift_screen_le5pct": "yes" if drift <= 5.0 else "no",
        })
        bins = record["binned"]
        for lo, hi in WINDOWS:
            binned_rows = [bins[i] for i in sorted(bins) if lo <= bins[i]["strain"] < hi]
            window_summary.append({
                "case_id": record["case_id"], "group": record["group"], "window": f"{lo:.1f}-{hi:.1f}",
                "eta_mean_Pa_s": float(np.mean([r["eta"] for r in binned_rows])) if binned_rows else math.nan,
                "temperature_mean_K": float(np.mean([r["temperature"] for r in binned_rows])) if binned_rows else math.nan,
            })
    for group, group_records in by_group.items():
        rows = [r for r in run_summary if r["group"] == group]
        eta = np.array([r["eta_4p5_5_Pa_s"] for r in rows], dtype=float)
        drift = np.array([r["drift_4p5_5_pct"] for r in rows], dtype=float)
        temp = np.array([r["temperature_4p5_5_K"] for r in rows], dtype=float)
        eta_prev = np.array([mean_in_window(r["trajectory"], "eta", 4.0, 4.5) for r in group_records])
        eta_delta = 100 * (eta.mean() - eta_prev.mean()) / abs(eta_prev.mean())
        chains = int(group_records[0]["chains"])
        rate_label = str(group_records[0]["rate_label"])
        group_summary.append({
            "group": group, "chains": chains, "rate_label": rate_label, "rate_fs-1": group_records[0]["rate"],
            "n_replicates": len(eta), "eta_4p5_5_mean_Pa_s": eta.mean(),
            "eta_4p5_5_sd_between_replicates_Pa_s": eta.std(ddof=1),
            "eta_4p5_5_sem_Pa_s": eta.std(ddof=1) / math.sqrt(len(eta)),
            "eta_4p5_5_min_Pa_s": eta.min(), "eta_4p5_5_max_Pa_s": eta.max(),
            "mean_drift_fit_4p5_5_pct": drift.mean(), "replicates_drift_le5pct": int(np.sum(drift <= 5.0)),
            "mean_temperature_4p5_5_K": temp.mean(), "temperature_sd_K": temp.std(ddof=1),
            "mean_eta_change_from4_0_4_5_to4_5_5_pct": eta_delta,
        })

    write_csv(ANALYSIS / "run_summary.csv", run_summary)
    write_csv(ANALYSIS / "window_summary.csv", window_summary)
    write_csv(ANALYSIS / "equilibration_summary.csv", equilibration_summary)
    write_csv(ANALYSIS / "group_summary.csv", group_summary)
    groups = {row["group"]: {"n": row["n_replicates"]} for row in group_summary}
    plot_fresh_viscosity(aggregate, groups)
    plot_temperature(aggregate)
    plot_terminal_comparison(run_summary)
    extension, extension_summary = extension_records()
    write_csv(ANALYSIS / "extension_summary.csv", extension_summary)
    plot_extensions(aggregate, extension)
    print(f"Analyzed {len(records)} fresh replicated UEF runs in {len(by_group)} conditions.")
    print(f"Wrote {len(run_summary)} run rows, {len(group_summary)} group summaries, and {len(extension_summary)} continuation summaries.")
    print(f"Figures: {FIGURES}")


if __name__ == "__main__":
    main()
