#!/usr/bin/env python3
"""Aggregate the completed three-size, twenty-rate CG4 extension matrix."""
from pathlib import Path
import csv
import json
import math
import statistics

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
RUNS = ROOT.parent
SIZES = (64, 96, 128)
RATE_FILE = ROOT / "rates.csv"
BIN_WIDTH = 0.05
PLATEAU_WINDOW = 0.5
PLATEAU_LIMIT = 0.05
ATM_FS_TO_PA_S = 1.01325e-10
COLORS = {64: "C0", 96: "C1", 128: "C2"}
MARKERS = {64: "o", 96: "s", 128: "^"}


def numeric_rows(path):
    rows = []
    for line in path.read_text().splitlines():
        if line.strip() and not line.startswith("#"):
            rows.append([float(v) for v in line.split()])
    return rows


def box_rows(path):
    found = []
    active = False
    for line in path.read_text(errors="replace").splitlines():
        if line.startswith("FLOW:"):
            active = True
            continue
        if not active:
            continue
        fields = line.split()
        if len(fields) == 12 and fields[0].lstrip("+-").isdigit():
            try:
                values = list(map(float, fields))
            except ValueError:
                continue
            found.append((int(values[0]), values[-3], values[-2], values[-1]))
    return found


def tensile_difference(row):
    return -(row[4] - 0.5 * (row[2] + row[3]))


def bin_curve(rows):
    bins = {}
    for row in rows:
        index = math.floor(row["strain"] / BIN_WIDTH)
        bins.setdefault(index, []).append(row["eta_Pa_s"])
    result = []
    for index, values in sorted(bins.items()):
        result.append({
            "strain_mid": (index + 0.5) * BIN_WIDTH,
            "eta_mean_Pa_s": statistics.mean(values),
            "samples": len(values),
        })
    return result


def plateau(bins):
    if not bins:
        return {"passed": False, "relative_drift": None}
    end = bins[-1]["strain_mid"]
    chosen = [b for b in bins if end - PLATEAU_WINDOW < b["strain_mid"] <= end]
    if len(chosen) < 5:
        return {"passed": False, "relative_drift": None}
    xs = [b["strain_mid"] for b in chosen]
    ys = [b["eta_mean_Pa_s"] for b in chosen]
    xbar, ybar = statistics.mean(xs), statistics.mean(ys)
    denom = sum((x - xbar) ** 2 for x in xs)
    slope = sum((x - xbar) * (y - ybar) for x, y in zip(xs, ys)) / denom
    relative_drift = abs(slope * PLATEAU_WINDOW / ybar) if ybar else float("inf")
    return {
        "start_strain": xs[0], "end_strain": xs[-1],
        "relative_drift": relative_drift,
        "passed": relative_drift <= PLATEAU_LIMIT,
    }


def main():
    with RATE_FILE.open() as f:
        rates = {int(row["index"]): row for row in csv.DictReader(f)}
    summaries, binned_rows = [], []
    for size in SIZES:
        parent = RUNS / f"cg4_size{size:03d}_b02_a08" / "rate_sweep_20261029"
        for index in sorted(rates):
            case = parent / f"rate_{index:02d}"
            rate = float(rates[index]["rate_fs^-1"])
            baseline = numeric_rows(case / "baseline_stress.dat")
            flow = numeric_rows(case / "extension_stress.dat")
            logs = sorted(case.glob("log.*.lammps"))
            if len(logs) != 1:
                raise RuntimeError(f"Expected one LAMMPS log in {case}, found {len(logs)}")
            boxes = box_rows(logs[0])
            box_by_step = {step: (lx, ly, lz) for step, lx, ly, lz in boxes}
            sigma0 = statistics.mean(tensile_difference(row) for row in baseline)
            matched = []
            for row in flow:
                step = int(row[0])
                dims = box_by_step.get(step)
                if dims is None:
                    continue
                lx, ly, lz = dims
                strain = math.log(lz / boxes[0][3])
                eta = (tensile_difference(row) - sigma0) / rate * ATM_FS_TO_PA_S
                matched.append({
                    "size_chains": size, "rate_index": index,
                    "rate_fs^-1": rate, "rate_s^-1": rate * 1e15,
                    "step": step, "strain": strain, "eta_Pa_s": eta,
                    "temperature_K": row[1], "Lx_A": lx, "Ly_A": ly, "Lz_A": lz,
                })
            if not matched:
                raise RuntimeError(f"No matching stress and thermo rows in {case}")
            bins = bin_curve(matched)
            for b in bins:
                binned_rows.append({
                    "size_chains": size, "rate_index": index,
                    "rate_fs^-1": rate, **b,
                })
            eta_final = bins[-1]["eta_mean_Pa_s"]
            temp = [r["temperature_K"] for r in matched]
            summary = {
                "size_chains": size,
                "rate_index": index,
                "rate_fs^-1": rate,
                "rate_s^-1": rate * 1e15,
                "flow_steps_requested": int(rates[index]["flow_steps"]),
                "hencky_strain_reached": matched[-1]["strain"],
                "mean_temperature_K": statistics.mean(temp),
                "temperature_sd_K": statistics.stdev(temp),
                "minimum_temperature_K": min(temp),
                "maximum_temperature_K": max(temp),
                "minimum_transverse_box_A": min(min(r["Lx_A"], r["Ly_A"]) for r in matched),
                "final_0.05_bin_eta_Pa_s": eta_final,
                "plateau_final_0.5_screen": plateau(bins),
                "stress_samples": len(matched),
                "dangerous_builds_zero": "Dangerous builds = 0" in logs[0].read_text(errors="replace"),
            }
            summaries.append(summary)

    summary_path = ROOT / "rate_sweep_summary.json"
    summary_path.write_text(json.dumps(summaries, indent=2) + "\n")
    with (ROOT / "rate_sweep_summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summaries[0]))
        writer.writeheader()
        for row in summaries:
            flat = dict(row)
            flat["plateau_final_0.5_screen"] = flat["plateau_final_0.5_screen"]["relative_drift"]
            writer.writerow(flat)
    with (ROOT / "rate_sweep_binned_curves.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(binned_rows[0]))
        writer.writeheader()
        writer.writerows(binned_rows)

    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.4), constrained_layout=True)
    for size in SIZES:
        group = [r for r in summaries if r["size_chains"] == size]
        group.sort(key=lambda r: r["rate_fs^-1"])
        color = COLORS[size]
        axes[0].plot([r["rate_s^-1"] for r in group],
                     [r["final_0.05_bin_eta_Pa_s"] for r in group],
                     color=color, alpha=0.45, zorder=2)
        axes[0].scatter([r["rate_s^-1"] for r in group],
                        [r["final_0.05_bin_eta_Pa_s"] for r in group],
                        marker=MARKERS[size], color=color, edgecolors="black",
                        linewidths=0.7, s=30, label=f"{size} chains", zorder=3)
        axes[1].plot([r["rate_s^-1"] for r in group],
                     [r["mean_temperature_K"] for r in group],
                     color=color, alpha=0.45, zorder=2)
        axes[1].scatter([r["rate_s^-1"] for r in group],
                        [r["mean_temperature_K"] for r in group],
                        marker=MARKERS[size], color=color, edgecolors="black",
                        linewidths=0.7, s=30, label=f"{size} chains", zorder=3)
    for ax in axes:
        ax.set_xscale("log")
        ax.grid(True, alpha=0.2, zorder=0)
        ax.legend(frameon=True)
        ax.set_xlabel("Extension rate (s$^{-1}$)")
    axes[0].set_ylabel("Transient $\\eta_E^+$ at strain 3 (Pa s)")
    axes[1].axhline(500.0, color="black", linestyle="--", linewidth=1.0, label="500 K target")
    axes[1].set_ylabel("Mean flow temperature (K)")
    axes[1].legend(frameon=True)
    fig.savefig(ROOT / "rate_response_at_strain3.png", dpi=300)
    fig.savefig(ROOT / "rate_response_at_strain3.pdf")


if __name__ == "__main__":
    main()
