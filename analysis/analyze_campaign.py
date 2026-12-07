#!/usr/bin/env python3
"""Summarize CG4 shear viscosity and relaxation stationarity for the campaign."""
import csv
import math
import re
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RUNS = ROOT.parent
ATM_FS_TO_PA_S = 1.01325e-10
BIN_WIDTH = 0.25
PLATEAU_WINDOW = 2.0
PLATEAU_DRIFT = 0.05
RATE_FS = 1.48817572082e-6
DT_FS = 20.0


def read_manifest():
    with (ROOT / "case_table.csv").open(newline="") as f:
        return list(csv.DictReader(f))


def numeric_rows(path):
    rows = []
    for line in path.read_text(errors="replace").splitlines():
        fields = line.split()
        if not fields:
            continue
        try:
            rows.append([float(x) for x in fields])
        except ValueError:
            continue
    return rows


def mean(values):
    return statistics.mean(values) if values else float("nan")


def read_frames(path):
    with path.open() as f:
        while True:
            line = f.readline()
            if not line:
                return
            if line.strip() != "ITEM: TIMESTEP":
                raise ValueError(f"Bad trajectory header in {path}: {line!r}")
            step = int(f.readline())
            if f.readline().strip() != "ITEM: NUMBER OF ATOMS":
                raise ValueError(f"Missing atom count in {path}")
            count = int(f.readline())
            if not f.readline().startswith("ITEM: BOX BOUNDS"):
                raise ValueError(f"Missing box bounds in {path}")
            bounds = [list(map(float, f.readline().split()[:2])) for _ in range(3)]
            lengths = [hi - lo for lo, hi in bounds]
            columns = f.readline().split()[2:]
            col = {name: i for i, name in enumerate(columns)}
            by_mol = defaultdict(list)
            for _ in range(count):
                fields = f.readline().split()
                atom = int(fields[col["id"]])
                mol = int(fields[col["mol"]])
                xyz = [float(fields[col[k]]) + int(fields[col["i" + k]]) * lengths[d]
                       for d, k in enumerate(("x", "y", "z"))]
                by_mol[mol].append((atom, xyz))
            yield step, by_mol


def structure_means(by_mol, nbackbone):
    rgs, rees = [], []
    msids = {s: [] for s in (16, 32, 64)}
    for mol in sorted(by_mol):
        atoms = sorted(by_mol[mol])
        xyz = [p for _, p in atoms]
        n = len(xyz)
        center = [sum(p[d] for p in xyz) / n for d in range(3)]
        rg = math.sqrt(sum(sum((p[d] - center[d]) ** 2 for d in range(3))
                           for p in xyz) / n)
        ree = math.sqrt(sum((xyz[nbackbone - 1][d] - xyz[0][d]) ** 2
                            for d in range(3)))
        rgs.append(rg)
        rees.append(ree)
        backbone = xyz[:nbackbone]
        for s in msids:
            r2s = [sum((backbone[i + s][d] - backbone[i][d]) ** 2
                       for d in range(3)) / s
                   for i in range(nbackbone - s)]
            msids[s].append(mean(r2s))
    return mean(rgs), mean(rees), {s: mean(values) for s, values in msids.items()}


def full_stage_steps(case_dir):
    runs = [int(x) for x in re.findall(r"^\s*run\s+(\d+)\s*$",
                                      (case_dir / "in.full").read_text(), re.M)]
    if not runs:
        raise ValueError(f"No run commands in {case_dir / 'in.full'}")
    return sum(runs[:-1]), sum(runs)


def analyze_relaxation(row):
    case_dir = RUNS / row["run_id"]
    dump = case_dir / "dump.relax.lammpstrj"
    if not dump.exists():
        return None
    start, end = full_stage_steps(case_dir)
    frames = []
    for step, mols in read_frames(dump):
        if start <= step <= end:
            rg, ree, msid = structure_means(mols, int(row["backbone_beads"]))
            frames.append((step, rg, ree, msid))
    if len(frames) < 4:
        return {"run_id": row["run_id"], "full_stage_start": start,
                "full_stage_end": end, "frames": len(frames),
                "rg_change_pct": None, "backbone_ree_change_pct": None}
    q = max(1, len(frames) // 4)
    first, last = frames[:q], frames[-q:]
    rg_first, rg_last = mean([x[1] for x in first]), mean([x[1] for x in last])
    ree_first, ree_last = mean([x[2] for x in first]), mean([x[2] for x in last])
    result = {"run_id": row["run_id"], "full_stage_start": start,
              "full_stage_end": end, "frames": len(frames),
              "first_quarter_rg_A": rg_first, "last_quarter_rg_A": rg_last,
              "rg_change_pct": 100.0 * (rg_last / rg_first - 1.0),
              "first_quarter_backbone_ree_A": ree_first,
              "last_quarter_backbone_ree_A": ree_last,
              "backbone_ree_change_pct": 100.0 * (ree_last / ree_first - 1.0)}
    for s in (16, 32, 64):
        first_msid = mean([x[3][s] for x in first])
        last_msid = mean([x[3][s] for x in last])
        result[f"first_quarter_R2_over_s_{s}_A2"] = first_msid
        result[f"last_quarter_R2_over_s_{s}_A2"] = last_msid
        result[f"R2_over_s_{s}_change_pct"] = 100.0 * (last_msid / first_msid - 1.0)
    return result


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def plateau_screen(bins):
    chosen = [b for b in bins if bins[-1]["strain_mid"] - PLATEAU_WINDOW
              < b["strain_mid"] <= bins[-1]["strain_mid"]]
    if len(chosen) < 5:
        return None
    xs = [b["strain_mid"] for b in chosen]
    ys = [b["eta_mean_Pa_s"] for b in chosen]
    xb, yb = mean(xs), mean(ys)
    denom = sum((x - xb) ** 2 for x in xs)
    slope = sum((x - xb) * (y - yb) for x, y in zip(xs, ys)) / denom
    drift = abs(slope * PLATEAU_WINDOW / yb) if yb else float("inf")
    return drift


def analyze_shear(row):
    case_dir = RUNS / row["run_id"]
    baseline_path = case_dir / "baseline_stress.dat"
    flow_path = case_dir / "shear_stress.dat"
    if not baseline_path.exists() or not flow_path.exists():
        return None, None
    base = numeric_rows(baseline_path)
    flow = numeric_rows(flow_path)
    if not base or not flow:
        return None, None
    p0 = [mean([r[i] for r in base]) for i in range(2, 8)]
    pxy0 = p0[3]
    # Baseline output is every 10 steps. For this restart, the last baseline
    # sample precedes flow start by one step.
    flow_start_step = int(base[-1][0]) + 1
    raw, groups = [], defaultdict(list)
    for r in flow:
        step = int(r[0])
        strain = (step - flow_start_step) * RATE_FS * DT_FS
        temp, pxx, pyy, pzz, pxy, pxz, pyz = r[1:8]
        eta = -(pxy - pxy0) / RATE_FS * ATM_FS_TO_PA_S
        n1_pa = -((pxx - p0[0]) - (pyy - p0[1])) * 101325.0
        n2_pa = -((pyy - p0[1]) - (pzz - p0[2])) * 101325.0
        raw.append({"run_id": row["run_id"], "step": step, "strain": strain,
                    "temperature_K": temp, "Pxx_atm": pxx, "Pyy_atm": pyy,
                    "Pzz_atm": pzz, "Pxy_atm": pxy, "Pxz_atm": pxz,
                    "Pyz_atm": pyz, "baseline_Pxy_atm": pxy0,
                    "eta_Pa_s": eta, "N1_Pa": n1_pa, "N2_Pa": n2_pa})
        groups[math.floor(strain / BIN_WIDTH)].append((strain, eta))
    bins = [{"run_id": row["run_id"], "strain_mid": (i + 0.5) * BIN_WIDTH,
             "eta_mean_Pa_s": mean([v[1] for v in vals]), "samples": len(vals)}
            for i, vals in sorted(groups.items())]
    drift = plateau_screen(bins)
    tail = [b["eta_mean_Pa_s"] for b in bins
            if bins[-1]["strain_mid"] - PLATEAU_WINDOW < b["strain_mid"] <= bins[-1]["strain_mid"]]
    summary = {"run_id": row["run_id"], "aim": row["aim"],
               "branches": row["branches"], "arm_beads": row["arm_beads"],
               "replica": row["replica"], "rate_s-1": row["rate_s-1"],
               "strain_reached": raw[-1]["strain"], "mean_flow_temperature_K": mean([x["temperature_K"] for x in raw]),
               "final_window_eta_Pa_s": mean(tail), "final_window_bins": len(tail),
               "final_window_relative_drift": drift,
               "plateau_screen_pass": drift is not None and drift <= PLATEAU_DRIFT}
    write_csv(case_dir / "shear_processed.csv", raw)
    return summary, bins


def aggregate_replicas(summaries):
    groups = defaultdict(list)
    for row in summaries:
        key = (row["aim"], row["branches"], row["arm_beads"])
        groups[key].append(row)
    out = []
    for key, rows in sorted(groups.items()):
        vals = [r["final_window_eta_Pa_s"] for r in rows]
        out.append({"aim": key[0], "branches": key[1], "arm_beads": key[2],
                    "replicates": len(rows), "mean_final_window_eta_Pa_s": mean(vals),
                    "replica_sd_Pa_s": statistics.stdev(vals) if len(vals) > 1 else None,
                    "replica_sem_Pa_s": statistics.stdev(vals) / math.sqrt(len(vals)) if len(vals) > 1 else None,
                    "runs_passing_drift_screen": sum(bool(r["plateau_screen_pass"]) for r in rows)})
    return out


def main():
    manifest = read_manifest()
    relaxation = [r for r in (analyze_relaxation(x) for x in manifest) if r is not None]
    write_csv(ROOT / "relaxation_stationarity.csv", relaxation)
    summaries, all_bins = [], []
    for row in manifest:
        summary, bins = analyze_shear(row)
        if summary:
            summaries.append(summary)
            all_bins.extend(bins)
    write_csv(ROOT / "shear_run_summary.csv", summaries)
    write_csv(ROOT / "shear_binned.csv", all_bins)
    if summaries:
        write_csv(ROOT / "shear_replica_summary.csv", aggregate_replicas(summaries))
    print(f"Relaxation checks: {len(relaxation)}; shear summaries: {len(summaries)}")
    print("Relaxation drift and plateau screens are diagnostics, not automatic equilibrium or steady-state claims.")


if __name__ == "__main__":
    main()

