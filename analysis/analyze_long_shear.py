#!/usr/bin/env python
"""Summarize strain-20 shear pilot stresses and replica agreement."""
import csv
import math
import os
import sys
from collections import defaultdict

ROOT = os.path.dirname(os.path.abspath(__file__))
DT_FS = None
RATE_FS = 1.48817572082e-6
ATM_FS_TO_PA_S = 1.01325e-10
BIN_WIDTH = 0.25
PLATEAU_WINDOW = 2.0
PLATEAU_DRIFT = 0.05


def csv_file(path, writing=False):
    if sys.version_info[0] < 3:
        return open(path, "wb" if writing else "rb")
    return open(path, "w" if writing else "r", newline="")


def mean(values):
    return sum(values) / float(len(values)) if values else float("nan")


def sample_sd(values):
    if len(values) < 2:
        return None
    m = mean(values)
    return math.sqrt(sum((v - m) ** 2 for v in values) / float(len(values) - 1))


def read_csv(path):
    f = csv_file(path)
    try:
        return list(csv.DictReader(f))
    finally:
        f.close()


def numeric_rows(path):
    rows = []
    for line in open(path, "r"):
        fields = line.split()
        if not fields:
            continue
        try:
            rows.append([float(x) for x in fields])
        except ValueError:
            continue
    return rows


def write_csv(path, rows, fields):
    if not rows:
        return
    f = csv_file(path, writing=True)
    try:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    finally:
        f.close()


def terminal_drift(bins):
    if not bins:
        return None
    end = bins[-1]["strain_mid"]
    chosen = [row for row in bins
              if end - PLATEAU_WINDOW < row["strain_mid"] <= end]
    if len(chosen) < 5:
        return None
    xs = [row["strain_mid"] for row in chosen]
    ys = [row["eta_mean_Pa_s"] for row in chosen]
    xb, yb = mean(xs), mean(ys)
    denom = sum((x - xb) ** 2 for x in xs)
    if not denom or not yb:
        return None
    slope = sum((x - xb) * (y - yb) for x, y in zip(xs, ys)) / denom
    return abs(slope * PLATEAU_WINDOW / yb)


def analyze(row):
    run_id = row["run_id"]
    case = os.path.join(ROOT, "long_shear_cases", run_id)
    base = numeric_rows(os.path.join(case, "baseline_stress.dat"))
    flow = numeric_rows(os.path.join(case, "long_shear_stress.dat"))
    if not base or not flow:
        raise ValueError("Missing shear stress series for " + run_id)
    p0 = [mean([r[i] for r in base]) for i in range(2, 8)]
    pxy0 = p0[3]
    dt = float(row["timestep_fs"])
    flow_start = int(base[-1][0]) + 1
    raw, groups = [], defaultdict(list)
    for r in flow:
        step = int(r[0])
        strain = (step - flow_start) * RATE_FS * dt
        temp, pxx, pyy, pzz, pxy, pxz, pyz = r[1:8]
        eta = -(pxy - pxy0) / RATE_FS * ATM_FS_TO_PA_S
        n1 = -((pxx - p0[0]) - (pyy - p0[1])) * 101325.0
        n2 = -((pyy - p0[1]) - (pzz - p0[2])) * 101325.0
        raw.append({"run_id": run_id, "step": step, "strain": strain,
                    "temperature_K": temp, "Pxx_atm": pxx, "Pyy_atm": pyy,
                    "Pzz_atm": pzz, "Pxy_atm": pxy, "Pxz_atm": pxz,
                    "Pyz_atm": pyz, "baseline_Pxy_atm": pxy0,
                    "eta_Pa_s": eta, "N1_Pa": n1, "N2_Pa": n2})
        groups[int(math.floor(strain / BIN_WIDTH))].append((strain, eta))
    bins = []
    for idx in sorted(groups):
        vals = groups[idx]
        bins.append({"run_id": run_id, "strain_mid": (idx + 0.5) * BIN_WIDTH,
                     "eta_mean_Pa_s": mean([x[1] for x in vals]),
                     "samples": len(vals)})
    drift = terminal_drift(bins)
    tail = [b["eta_mean_Pa_s"] for b in bins
            if bins[-1]["strain_mid"] - PLATEAU_WINDOW < b["strain_mid"] <= bins[-1]["strain_mid"]]
    summary = {"run_id": run_id, "aim": row["aim"], "branches": row["branches"],
               "arm_beads": row["arm_beads"], "replica": row["replica"],
               "timestep_fs": dt, "rate_s-1": row["rate_s-1"],
               "strain_reached": raw[-1]["strain"],
               "mean_flow_temperature_K": mean([x["temperature_K"] for x in raw]),
               "terminal_window_eta_Pa_s": mean([x["eta_mean_Pa_s"] for x in tail]),
               "terminal_window_relative_drift": drift,
               "plateau_screen_pass": int(drift is not None and drift <= PLATEAU_DRIFT)}
    write_csv(os.path.join(case, "long_shear_processed.csv"), raw,
              ["run_id", "step", "strain", "temperature_K", "Pxx_atm", "Pyy_atm",
               "Pzz_atm", "Pxy_atm", "Pxz_atm", "Pyz_atm", "baseline_Pxy_atm",
               "eta_Pa_s", "N1_Pa", "N2_Pa"])
    return summary, bins


def main():
    rows = read_csv(os.path.join(ROOT, "long_shear_manifest.csv"))
    summaries, all_bins = [], []
    for row in rows:
        summary, bins = analyze(row)
        summaries.append(summary)
        all_bins.extend(bins)
    write_csv(os.path.join(ROOT, "long_shear_run_summary.csv"), summaries,
              ["run_id", "aim", "branches", "arm_beads", "replica", "timestep_fs",
               "rate_s-1", "strain_reached", "mean_flow_temperature_K",
               "terminal_window_eta_Pa_s", "terminal_window_relative_drift",
               "plateau_screen_pass"])
    write_csv(os.path.join(ROOT, "long_shear_binned.csv"), all_bins,
              ["run_id", "strain_mid", "eta_mean_Pa_s", "samples"])
    groups = defaultdict(list)
    for row in summaries:
        groups[(row["aim"], row["branches"], row["arm_beads"])].append(row)
    aggregate = []
    for key, items in sorted(groups.items()):
        vals = [float(x["terminal_window_eta_Pa_s"]) for x in items]
        aggregate.append({"aim": key[0], "branches": key[1], "arm_beads": key[2],
                          "replicas": len(items), "mean_terminal_eta_Pa_s": mean(vals),
                          "replica_sd_Pa_s": sample_sd(vals),
                          "replica_sem_Pa_s": (sample_sd(vals) / math.sqrt(len(vals))
                                               if len(items) > 1 else None),
                          "runs_passing_drift_screen": sum(int(x["plateau_screen_pass"])
                                                           for x in items)})
    write_csv(os.path.join(ROOT, "long_shear_replica_summary.csv"), aggregate,
              ["aim", "branches", "arm_beads", "replicas", "mean_terminal_eta_Pa_s",
               "replica_sd_Pa_s", "replica_sem_Pa_s", "runs_passing_drift_screen"])
    print("Analyzed %d strain-20 shear runs; %d pass the final-window drift screen." %
          (len(summaries), sum(int(x["plateau_screen_pass"]) for x in summaries)))
    print("A drift-screen pass is not by itself evidence of steady viscosity.")


if __name__ == "__main__":
    main()
