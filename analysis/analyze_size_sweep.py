#!/usr/bin/env python3
"""Analyze same-rate CG4 extension runs for a finite-size/plateau screen."""
from pathlib import Path
import csv
import json
import math
import statistics

import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
CASES = [
    (64, HERE.parent / "cg4_size064_b02_a08"),
    (96, HERE.parent / "cg4_size096_b02_a08"),
    (128, HERE.parent / "cg4_size128_b02_a08"),
]
RATE_FS = 5.0e-6
ATM_FS_TO_PA_S = 1.01325e-10
BIN_WIDTH = 0.05
PLATEAU_WINDOW = 0.5
MAX_RELATIVE_DRIFT = 0.05
COLORS = {64: "C0", 96: "C1", 128: "C2"}
MARKERS = {64: "o", 96: "s", 128: "^"}


def numeric_rows(path):
    rows = []
    for line in path.read_text().splitlines():
        if line.strip() and not line.startswith("#"):
            rows.append([float(value) for value in line.split()])
    return rows


def load_case(chains, path):
    baseline = numeric_rows(path / "baseline_stress.dat")
    flow = numeric_rows(path / "extension_stress.dat")
    logs = sorted(path.glob("log.*.lammps"), key=lambda p: p.stat().st_mtime)
    box = []
    for log in logs:
        active = False
        for line in log.read_text(errors="replace").splitlines():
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
                box.append((int(values[0]), values[-3], values[-2], values[-1]))
    if not baseline or not flow or not box:
        raise RuntimeError(f"Missing baseline, flow, or box data in {path}")
    box_by_step = {row[0]: row[1:] for row in box}
    sigma0 = statistics.mean(-(row[4] - 0.5 * (row[2] + row[3])) for row in baseline)
    initial_lz = box[0][3]
    rows = []
    for sample in flow:
        step = int(sample[0])
        if step not in box_by_step:
            continue
        lx, ly, lz = box_by_step[step]
        strain = math.log(lz / initial_lz)
        stress = -(sample[4] - 0.5 * (sample[2] + sample[3])) - sigma0
        rows.append({
            "chains": chains,
            "step": step,
            "hencky_strain": strain,
            "temperature_K": sample[1],
            "eta_E_plus_Pa_s": stress / RATE_FS * ATM_FS_TO_PA_S,
            "Lx_A": lx, "Ly_A": ly, "Lz_A": lz,
        })
    if not rows:
        raise RuntimeError(f"No matched flow stress and box samples in {path}")
    return rows


def bin_rows(rows):
    bins = {}
    for row in rows:
        index = math.floor(row["hencky_strain"] / BIN_WIDTH)
        bins.setdefault(index, []).append(row["eta_E_plus_Pa_s"])
    result = []
    for index, values in sorted(bins.items()):
        result.append({
            "strain_mid": (index + 0.5) * BIN_WIDTH,
            "eta_mean_Pa_s": statistics.mean(values),
            "eta_sd_Pa_s": statistics.stdev(values) if len(values) > 1 else 0.0,
            "samples": len(values),
        })
    return result


def plateau_screen(bins):
    if not bins:
        return {"passed_screen": False, "relative_change_over_window": None}
    end = bins[-1]["strain_mid"]
    selected = [b for b in bins if end - PLATEAU_WINDOW < b["strain_mid"] <= end]
    if len(selected) < 5:
        return {"passed_screen": False, "relative_change_over_window": None}
    xs = [b["strain_mid"] for b in selected]
    ys = [b["eta_mean_Pa_s"] for b in selected]
    mean_y = statistics.mean(ys)
    xbar, ybar = statistics.mean(xs), mean_y
    slope = sum((x - xbar) * (y - ybar) for x, y in zip(xs, ys)) / sum((x - xbar) ** 2 for x in xs)
    relative = abs(slope * PLATEAU_WINDOW / mean_y) if mean_y else float("inf")
    return {
        "window_start_strain": xs[0],
        "window_end_strain": xs[-1],
        "relative_change_over_window": relative,
        "passed_screen": relative <= MAX_RELATIVE_DRIFT,
        "criteria": f"linear-fit drift <= {MAX_RELATIVE_DRIFT:.0%} over final {PLATEAU_WINDOW:g} strain",
    }


def main():
    all_rows, summary = [], {}
    fig, ax = plt.subplots(figsize=(7.2, 4.6), constrained_layout=True)
    for chains, path in CASES:
        rows = load_case(chains, path)
        bins = bin_rows(rows)
        all_rows.extend(rows)
        for row in bins:
            row["chains"] = chains
        series = COLORS[chains]
        ax.plot([b["strain_mid"] for b in bins], [b["eta_mean_Pa_s"] for b in bins],
                color=series, alpha=0.55, zorder=2)
        ax.scatter([b["strain_mid"] for b in bins], [b["eta_mean_Pa_s"] for b in bins],
                   color=series, marker=MARKERS[chains], edgecolors="black", linewidths=0.7,
                   s=34, label=f"{chains} chains", zorder=3)
        summary[str(chains)] = {
            "hencky_strain_reached": rows[-1]["hencky_strain"],
            "minimum_transverse_box_A": min(min(r["Lx_A"], r["Ly_A"]) for r in rows),
            "mean_flow_temperature_K": statistics.mean(r["temperature_K"] for r in rows),
            "final_0.05_strain_bin_eta_E_plus_Pa_s": bins[-1]["eta_mean_Pa_s"],
            "plateau_screen": plateau_screen(bins),
            "stress_samples": len(rows),
        }
    ax.set_xlabel("Hencky strain, $\\epsilon_{zz}=\\ln(L_z/L_{z,0})$")
    ax.set_ylabel("Transient extensional viscosity, $\\eta_E^+$ (Pa s)")
    ax.grid(True, alpha=0.2, zorder=0)
    ax.legend(frameon=True)
    fig.savefig(HERE / "viscosity_by_system_size.png", dpi=300)
    fig.savefig(HERE / "viscosity_by_system_size.pdf")
    with (HERE / "viscosity_timeseries.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)
    (HERE / "size_sweep_summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
