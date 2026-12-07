#!/usr/bin/env python
"""Python 2.7/3-compatible CG4 campaign analysis for Caviness."""
import csv
import glob
import math
import os
import re
import sys
from collections import defaultdict

ROOT = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.dirname(ROOT)
RATE_FS = 1.48817572082e-6
DT_FS = 20.0
ATM_FS_TO_PA_S = 1.01325e-10
BIN_WIDTH = 0.25
PLATEAU_WINDOW = 2.0
PLATEAU_DRIFT = 0.05
MSID_SEPARATIONS = (16, 32, 64)


def csv_file(path, writing=False):
    if sys.version_info[0] < 3:
        return open(path, "wb" if writing else "rb")
    return open(path, "w" if writing else "r", newline="")


def avg(values):
    if not values:
        return float("nan")
    return sum(values) / float(len(values))


def sample_sd(values):
    if len(values) < 2:
        return None
    m = avg(values)
    return math.sqrt(sum((x - m) ** 2 for x in values) / float(len(values) - 1))


def write_csv(path, rows, fields):
    if not rows:
        return
    f = csv_file(path, writing=True)
    try:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    finally:
        f.close()


def read_manifest():
    f = csv_file(os.path.join(ROOT, "case_table.csv"))
    try:
        return list(csv.DictReader(f))
    finally:
        f.close()


def numeric_rows(path):
    rows = []
    f = open(path, "r")
    try:
        for line in f:
            fields = line.split()
            if not fields:
                continue
            try:
                rows.append([float(x) for x in fields])
            except ValueError:
                continue
    finally:
        f.close()
    return rows


def frame_iter(path):
    f = open(path, "r")
    try:
        while True:
            line = f.readline()
            if not line:
                return
            if line.strip() != "ITEM: TIMESTEP":
                raise ValueError("Bad dump header in %s: %r" % (path, line))
            step = int(f.readline())
            if f.readline().strip() != "ITEM: NUMBER OF ATOMS":
                raise ValueError("Missing atom-count header in %s" % path)
            count = int(f.readline())
            if not f.readline().startswith("ITEM: BOX BOUNDS"):
                raise ValueError("Missing box-bounds header in %s" % path)
            bounds = [map(float, f.readline().split()[:2]) for unused in range(3)]
            bounds = [[float(x) for x in row] for row in bounds]
            lengths = [hi - lo for lo, hi in bounds]
            columns = f.readline().split()[2:]
            col = dict((name, i) for i, name in enumerate(columns))
            by_mol = defaultdict(list)
            for unused in range(count):
                fields = f.readline().split()
                atom = int(fields[col["id"]])
                mol = int(fields[col["mol"]])
                xyz = [float(fields[col[k]]) + int(fields[col["i" + k]]) * lengths[d]
                       for d, k in enumerate(("x", "y", "z"))]
                by_mol[mol].append((atom, xyz))
            yield step, by_mol
    finally:
        f.close()


def structure_means(by_mol, nbackbone):
    rgs, rees = [], []
    msids = dict((s, []) for s in MSID_SEPARATIONS)
    for mol in sorted(by_mol):
        atoms = sorted(by_mol[mol])
        xyz = [p for atom, p in atoms]
        n = len(xyz)
        center = [sum(p[d] for p in xyz) / float(n) for d in range(3)]
        rg2 = sum(sum((p[d] - center[d]) ** 2 for d in range(3)) for p in xyz) / float(n)
        ree2 = sum((xyz[nbackbone - 1][d] - xyz[0][d]) ** 2 for d in range(3))
        rgs.append(math.sqrt(rg2))
        rees.append(math.sqrt(ree2))
        backbone = xyz[:nbackbone]
        for s in MSID_SEPARATIONS:
            r2s = []
            for i in range(nbackbone - s):
                r2 = sum((backbone[i + s][d] - backbone[i][d]) ** 2 for d in range(3))
                r2s.append(r2 / float(s))
            msids[s].append(avg(r2s))
    return avg(rgs), avg(rees), dict((s, avg(v)) for s, v in msids.items())


def stage_steps(case_dir):
    f = open(os.path.join(case_dir, "in.full"), "r")
    try:
        text = f.read()
    finally:
        f.close()
    runs = [int(x) for x in re.findall(r"^\s*run\s+(\d+)\s*$", text, re.M)]
    if not runs:
        raise ValueError("No run commands in %s" % case_dir)
    return sum(runs[:-1]), sum(runs)


def thermo_timeseries(case_dir, start, end, run_id):
    paths = glob.glob(os.path.join(case_dir, "log.full.*.lammps"))
    if not paths:
        return []
    path = max(paths, key=os.path.getmtime)
    rows, header = [], None
    f = open(path, "r")
    try:
        for line in f:
            fields = line.split()
            if fields and fields[0] == "Step" and "Temp" in fields and "Density" in fields:
                header = fields
                continue
            if not header:
                continue
            try:
                values = [float(x) for x in fields]
            except ValueError:
                header = None
                continue
            if len(values) != len(header):
                header = None
                continue
            data = dict(zip(header, values))
            step = int(data["Step"])
            if start <= step <= end:
                rows.append({"run_id": run_id, "step": step,
                             "temperature_K": data["Temp"],
                             "density_g_cm3": data["Density"]})
    finally:
        f.close()
    return rows


def analyze_relaxation(row):
    case_dir = os.path.join(RUNS, row["run_id"])
    dump = os.path.join(case_dir, "dump.relax.lammpstrj")
    if not os.path.isfile(dump):
        return None
    start, end = stage_steps(case_dir)
    frames = []
    time_rows = []
    for step, mols in frame_iter(dump):
        if start <= step <= end:
            rg, ree, msid = structure_means(mols, int(row["backbone_beads"]))
            frames.append((step, rg, ree, msid))
            time_rows.append({"run_id": row["run_id"], "step": step,
                              "Rg_A": rg, "backbone_Ree_A": ree,
                              "R2_over_s_16_A2": msid[16],
                              "R2_over_s_32_A2": msid[32],
                              "R2_over_s_64_A2": msid[64]})
    if len(frames) < 4:
        return None
    q = max(1, len(frames) // 4)
    first, last = frames[:q], frames[-q:]
    rg1, rg2 = avg([x[1] for x in first]), avg([x[1] for x in last])
    ree1, ree2 = avg([x[2] for x in first]), avg([x[2] for x in last])
    result = {"run_id": row["run_id"], "full_stage_start": start,
              "full_stage_end": end, "frames": len(frames),
              "first_quarter_rg_A": rg1, "last_quarter_rg_A": rg2,
              "rg_change_pct": 100.0 * (rg2 / rg1 - 1.0),
              "first_quarter_backbone_ree_A": ree1,
              "last_quarter_backbone_ree_A": ree2,
              "backbone_ree_change_pct": 100.0 * (ree2 / ree1 - 1.0)}
    for s in MSID_SEPARATIONS:
        v1 = avg([x[3][s] for x in first])
        v2 = avg([x[3][s] for x in last])
        result["first_quarter_R2_over_s_%d_A2" % s] = v1
        result["last_quarter_R2_over_s_%d_A2" % s] = v2
        result["R2_over_s_%d_change_pct" % s] = 100.0 * (v2 / v1 - 1.0)
    thermo_rows = thermo_timeseries(case_dir, start, end, row["run_id"])
    return result, time_rows, thermo_rows


def plateau_drift(bins):
    if not bins:
        return None
    end = bins[-1]["strain_mid"]
    chosen = [b for b in bins if end - PLATEAU_WINDOW < b["strain_mid"] <= end]
    if len(chosen) < 5:
        return None
    xs = [b["strain_mid"] for b in chosen]
    ys = [b["eta_mean_Pa_s"] for b in chosen]
    xb, yb = avg(xs), avg(ys)
    denom = sum((x - xb) ** 2 for x in xs)
    if not denom or not yb:
        return None
    slope = sum((x - xb) * (y - yb) for x, y in zip(xs, ys)) / denom
    return abs(slope * PLATEAU_WINDOW / yb)


def analyze_shear(row):
    case_dir = os.path.join(RUNS, row["run_id"])
    baseline_path = os.path.join(case_dir, "baseline_stress.dat")
    flow_path = os.path.join(case_dir, "shear_stress.dat")
    if not os.path.isfile(baseline_path) or not os.path.isfile(flow_path):
        return None, []
    base, flow = numeric_rows(baseline_path), numeric_rows(flow_path)
    if not base or not flow:
        return None, []
    p0 = [avg([r[i] for r in base]) for i in range(2, 8)]
    pxy0 = p0[3]
    # Baseline output is every 10 steps. For this restart, the last baseline
    # sample precedes flow start by one step.
    flow_start_step = int(base[-1][0]) + 1
    raw, grouped = [], defaultdict(list)
    for r in flow:
        step = int(r[0])
        strain = (step - flow_start_step) * RATE_FS * DT_FS
        temp, pxx, pyy, pzz, pxy, pxz, pyz = r[1:8]
        eta = -(pxy - pxy0) / RATE_FS * ATM_FS_TO_PA_S
        n1 = -((pxx - p0[0]) - (pyy - p0[1])) * 101325.0
        n2 = -((pyy - p0[1]) - (pzz - p0[2])) * 101325.0
        raw.append({"run_id": row["run_id"], "step": step, "strain": strain,
                    "temperature_K": temp, "Pxx_atm": pxx, "Pyy_atm": pyy,
                    "Pzz_atm": pzz, "Pxy_atm": pxy, "Pxz_atm": pxz, "Pyz_atm": pyz,
                    "baseline_Pxy_atm": pxy0, "eta_Pa_s": eta, "N1_Pa": n1, "N2_Pa": n2})
        grouped[int(math.floor(strain / BIN_WIDTH))].append((strain, eta))
    bins = []
    for idx in sorted(grouped):
        vals = grouped[idx]
        bins.append({"run_id": row["run_id"], "strain_mid": (idx + 0.5) * BIN_WIDTH,
                     "eta_mean_Pa_s": avg([v[1] for v in vals]), "samples": len(vals)})
    drift = plateau_drift(bins)
    tail = [b["eta_mean_Pa_s"] for b in bins
            if bins[-1]["strain_mid"] - PLATEAU_WINDOW < b["strain_mid"] <= bins[-1]["strain_mid"]]
    summary = {"run_id": row["run_id"], "aim": row["aim"],
               "branches": row["branches"], "arm_beads": row["arm_beads"],
               "replica": row["replica"], "rate_s-1": row["rate_s-1"],
               "strain_reached": raw[-1]["strain"],
               "mean_flow_temperature_K": avg([v["temperature_K"] for v in raw]),
               "final_window_eta_Pa_s": avg(tail), "final_window_bins": len(tail),
               "final_window_relative_drift": drift,
               "plateau_screen_pass": int(drift is not None and drift <= PLATEAU_DRIFT)}
    fields = ["run_id", "step", "strain", "temperature_K", "Pxx_atm", "Pyy_atm",
              "Pzz_atm", "Pxy_atm", "Pxz_atm", "Pyz_atm", "baseline_Pxy_atm",
              "eta_Pa_s", "N1_Pa", "N2_Pa"]
    write_csv(os.path.join(case_dir, "shear_processed.csv"), raw, fields)
    return summary, bins


def main():
    manifest = read_manifest()
    relax_data = [x for x in [analyze_relaxation(r) for r in manifest] if x is not None]
    relax_rows = [x[0] for x in relax_data]
    relax_fields = ["run_id", "full_stage_start", "full_stage_end", "frames",
                    "first_quarter_rg_A", "last_quarter_rg_A", "rg_change_pct",
                    "first_quarter_backbone_ree_A", "last_quarter_backbone_ree_A",
                    "backbone_ree_change_pct"]
    for s in MSID_SEPARATIONS:
        relax_fields.extend(["first_quarter_R2_over_s_%d_A2" % s,
                             "last_quarter_R2_over_s_%d_A2" % s,
                             "R2_over_s_%d_change_pct" % s])
    write_csv(os.path.join(ROOT, "relaxation_stationarity.csv"), relax_rows, relax_fields)
    structure_rows = [item for analysis in relax_data for item in analysis[1]]
    write_csv(os.path.join(ROOT, "relaxation_structure_timeseries.csv"), structure_rows,
              ["run_id", "step", "Rg_A", "backbone_Ree_A", "R2_over_s_16_A2",
               "R2_over_s_32_A2", "R2_over_s_64_A2"])
    thermo_rows = [item for analysis in relax_data for item in analysis[2]]
    write_csv(os.path.join(ROOT, "relaxation_thermo_timeseries.csv"), thermo_rows,
              ["run_id", "step", "temperature_K", "density_g_cm3"])

    summaries, binned = [], []
    for row in manifest:
        summary, bins = analyze_shear(row)
        if summary:
            summaries.append(summary)
            binned.extend(bins)
    summary_fields = ["run_id", "aim", "branches", "arm_beads", "replica", "rate_s-1",
                      "strain_reached", "mean_flow_temperature_K", "final_window_eta_Pa_s",
                      "final_window_bins", "final_window_relative_drift", "plateau_screen_pass"]
    write_csv(os.path.join(ROOT, "shear_run_summary.csv"), summaries, summary_fields)
    write_csv(os.path.join(ROOT, "shear_binned.csv"), binned,
              ["run_id", "strain_mid", "eta_mean_Pa_s", "samples"])
    if summaries:
        grouped = defaultdict(list)
        for row in summaries:
            grouped[(row["aim"], row["branches"], row["arm_beads"])].append(row)
        aggregates = []
        for key in sorted(grouped):
            vals = [float(r["final_window_eta_Pa_s"]) for r in grouped[key]]
            sd = sample_sd(vals)
            aggregates.append({"aim": key[0], "branches": key[1], "arm_beads": key[2],
                               "replicates": len(vals), "mean_final_window_eta_Pa_s": avg(vals),
                               "replica_sd_Pa_s": sd,
                               "replica_sem_Pa_s": sd / math.sqrt(len(vals)) if sd is not None else None,
                               "runs_passing_drift_screen": sum(int(r["plateau_screen_pass"]) for r in grouped[key])})
        write_csv(os.path.join(ROOT, "shear_replica_summary.csv"), aggregates,
                  ["aim", "branches", "arm_beads", "replicates",
                   "mean_final_window_eta_Pa_s", "replica_sd_Pa_s",
                   "replica_sem_Pa_s", "runs_passing_drift_screen"])
    print("Relaxation checks: %d; shear summaries: %d" % (len(relax_rows), len(summaries)))
    print("Drift and plateau screens are diagnostics, not automatic equilibrium claims.")


if __name__ == "__main__":
    main()

