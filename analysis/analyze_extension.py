#!/usr/bin/env python
"""Review structural and thermal drift across the original and added relaxation."""
import csv
import glob
import math
import os
import sys
from collections import defaultdict

ROOT = os.path.dirname(os.path.abspath(__file__))
OLD = "cg4_shear_branching_20261111"
RUNS_ROOT = os.path.dirname(ROOT)
CAMPAIGN_ROOT = os.path.join(RUNS_ROOT, OLD)
sys.path.insert(0, CAMPAIGN_ROOT)
import analyze_campaign_py27 as old_analysis

METRICS = ("Rg_A", "backbone_Ree_A", "R2_over_s_16_A2",
           "R2_over_s_32_A2", "R2_over_s_64_A2")
LOCAL_METRICS = ("mean_bond_length_A", "sd_bond_length_A",
                 "mean_angle_deg", "sd_angle_deg")
STRUCTURE_TOL_PCT = 5.0
TEMP_TREND_TOL_K = 2.0
TEMP_TARGET_TOL_K = 5.0


def csv_file(path, writing=False):
    if sys.version_info[0] < 3:
        return open(path, "wb" if writing else "rb")
    return open(path, "w" if writing else "r", newline="")


def mean(values):
    return sum(values) / float(len(values)) if values else float("nan")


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


def manifest_rows():
    f = csv_file(os.path.join(ROOT, "extension_case_table.csv"))
    try:
        return list(csv.DictReader(f))
    finally:
        f.close()


def topology_terms(data_path):
    bonds, angles = [], []
    section = None
    headings = set(("Masses", "Atoms", "Velocities", "Bonds", "Angles",
                    "Dihedrals", "Impropers"))
    for line in open(data_path, "r"):
        fields = line.split()
        if not fields:
            continue
        if fields[0] in headings:
            section = fields[0]
            continue
        if section not in ("Bonds", "Angles"):
            continue
        try:
            values = [int(x) for x in fields]
        except ValueError:
            continue
        if section == "Bonds" and len(values) >= 4:
            bonds.append((values[2], values[3]))
        elif section == "Angles" and len(values) >= 5:
            angles.append((values[2], values[3], values[4]))
    return bonds, angles


def geometry_means(by_mol, bonds, angles):
    positions = {}
    for atoms in by_mol.values():
        for atom, xyz in atoms:
            positions[atom] = xyz
    bond_lengths = []
    for a, b in bonds:
        pa, pb = positions[a], positions[b]
        bond_lengths.append(math.sqrt(sum((pa[d] - pb[d]) ** 2 for d in range(3))))
    angle_values = []
    for a, center, c in angles:
        pa, pb, pc = positions[a], positions[center], positions[c]
        u = [pa[d] - pb[d] for d in range(3)]
        v = [pc[d] - pb[d] for d in range(3)]
        nu = math.sqrt(sum(x * x for x in u))
        nv = math.sqrt(sum(x * x for x in v))
        cosine = sum(u[d] * v[d] for d in range(3)) / (nu * nv)
        cosine = max(-1.0, min(1.0, cosine))
        angle_values.append(math.degrees(math.acos(cosine)))
    return {"mean_bond_length_A": mean(bond_lengths),
            "sd_bond_length_A": old_analysis.sample_sd(bond_lengths),
            "mean_angle_deg": mean(angle_values),
            "sd_angle_deg": old_analysis.sample_sd(angle_values)}


def metrics_from_dump(path, nbackbone, bonds, angles, low=None, high=None, source=""):
    result, series = [], []
    for step, mols in old_analysis.frame_iter(path):
        if low is not None and step < low:
            continue
        if high is not None and step > high:
            continue
        rg, ree, msid = old_analysis.structure_means(mols, nbackbone)
        row = {"step": step, "Rg_A": rg, "backbone_Ree_A": ree,
               "R2_over_s_16_A2": msid[16],
               "R2_over_s_32_A2": msid[32],
               "R2_over_s_64_A2": msid[64]}
        row.update(geometry_means(mols, bonds, angles))
        result.append(row)
        if source:
            row["source"] = source
            series.append(row)
    return result, series


def average_window(rows):
    names = METRICS + LOCAL_METRICS
    return dict((name, mean([float(row[name]) for row in rows])) for name in names)


def relative_changes(first, last):
    return dict((name, 100.0 * (last[name] / first[name] - 1.0))
                for name in METRICS)


def thermo_rows(case_dir, run_id, pattern="log.extension.*.lammps"):
    paths = glob.glob(os.path.join(case_dir, pattern))
    if not paths:
        return []
    path = max(paths, key=os.path.getmtime)
    out, header = [], None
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
            out.append({"run_id": run_id, "step": int(data["Step"]),
                        "temperature_K": data["Temp"],
                        "density_g_cm3": data["Density"],
                        "pressure_atm": data.get("Press", float("nan")),
                        "Pxx_atm": data.get("Pxx", float("nan")),
                        "Pyy_atm": data.get("Pyy", float("nan")),
                        "Pzz_atm": data.get("Pzz", float("nan")),
                        "Pxy_atm": data.get("Pxy", float("nan"))})
    finally:
        f.close()
    return out


def analyze_one(row):
    run_id = row["run_id"]
    nbackbone = int(row["backbone_beads"])
    old_case = os.path.join(RUNS_ROOT, run_id)
    bonds, angles = topology_terms(os.path.join(old_case, "branched.data"))
    old_dump = os.path.join(old_case, "dump.relax.lammpstrj")
    old_start, old_end = old_analysis.stage_steps(old_case)
    old_all, old_series = metrics_from_dump(
        old_dump, nbackbone, bonds, angles, old_start, old_end, "original")
    new_case = os.path.join(ROOT, "extension_cases", run_id)
    new_dump = os.path.join(new_case, "dump.extension.lammpstrj")
    new_all, new_series = metrics_from_dump(new_dump, nbackbone, bonds, angles,
                                            source="extension")
    if len(old_all) < 4 or len(new_all) < 8:
        raise ValueError("%s has too few structural frames: original=%d extension=%d" %
                         (run_id, len(old_all), len(new_all)))
    old_q = max(1, len(old_all) // 4)
    new_q = max(1, len(new_all) // 4)
    old_last = average_window(old_all[-old_q:])
    new_first = average_window(new_all[:new_q])
    new_last = average_window(new_all[-new_q:])
    ext_change = relative_changes(new_first, new_last)
    old_to_final = relative_changes(old_last, new_last)

    thermal = thermo_rows(new_case, run_id)
    if not thermal:
        raise ValueError("%s has no parseable extension thermo rows" % run_id)
    tq = max(1, len(thermal) // 10)
    t_first = mean([x["temperature_K"] for x in thermal[:tq]])
    t_last = mean([x["temperature_K"] for x in thermal[-tq:]])
    t_mean = mean([x["temperature_K"] for x in thermal])
    density_mean = mean([x["density_g_cm3"] for x in thermal])
    pressure_means = dict((name, mean([x[name] for x in thermal]))
                          for name in ("pressure_atm", "Pxx_atm", "Pyy_atm",
                                       "Pzz_atm", "Pxy_atm"))
    temp_pass = (abs(t_last - t_first) <= TEMP_TREND_TOL_K and
                 abs(t_mean - 500.0) <= TEMP_TARGET_TOL_K)
    structure_pass = all(abs(ext_change[x]) <= STRUCTURE_TOL_PCT for x in METRICS)
    local_change = dict((name, new_last[name] - new_first[name]) for name in LOCAL_METRICS)
    local_pass = (abs(local_change["mean_bond_length_A"]) <= 0.02 and
                  abs(local_change["sd_bond_length_A"]) <= 0.02 and
                  abs(local_change["mean_angle_deg"]) <= 1.0 and
                  abs(local_change["sd_angle_deg"]) <= 2.0)
    out = {"run_id": run_id, "aim": row["aim"], "branches": row["branches"],
           "arm_beads": row["arm_beads"], "replica": row["replica"],
           "original_frames": len(old_all), "extension_frames": len(new_all),
           "extension_mean_temperature_K": t_mean,
           "extension_first_decile_temperature_K": t_first,
           "extension_last_decile_temperature_K": t_last,
           "temperature_change_K": t_last - t_first,
           "extension_mean_density_g_cm3": density_mean,
           "local_geometry_screen_pass": int(local_pass),
           "temperature_screen_pass": int(temp_pass),
           "structure_screen_pass": int(structure_pass),
           "combined_screen_pass": int(temp_pass and structure_pass and local_pass)}
    out.update(pressure_means)
    for name in METRICS:
        out["extension_first_quarter_" + name] = new_first[name]
        out["extension_last_quarter_" + name] = new_last[name]
        out["extension_change_pct_" + name] = ext_change[name]
        out["original_last_to_extension_last_pct_" + name] = old_to_final[name]
    for name in LOCAL_METRICS:
        out["extension_first_quarter_" + name] = new_first[name]
        out["extension_last_quarter_" + name] = new_last[name]
        out["extension_change_" + name] = local_change[name]
    series = []
    for source, values in (("original", old_series), ("extension", new_series)):
        for item in values:
            entry = {"run_id": run_id, "source": source, "step": item["step"]}
            for name in METRICS + LOCAL_METRICS:
                entry[name] = item[name]
            series.append(entry)
    return out, series, thermal


def main():
    manifest = manifest_rows()
    summaries, structures, thermal = [], [], []
    for row in manifest:
        summary, structure_rows, thermo = analyze_one(row)
        summaries.append(summary)
        structures.extend(structure_rows)
        thermal.extend(thermo)
    fields = ["run_id", "aim", "branches", "arm_beads", "replica",
              "original_frames", "extension_frames", "extension_mean_temperature_K",
              "extension_first_decile_temperature_K", "extension_last_decile_temperature_K",
              "temperature_change_K", "extension_mean_density_g_cm3",
              "pressure_atm", "Pxx_atm", "Pyy_atm", "Pzz_atm", "Pxy_atm",
              "local_geometry_screen_pass", "temperature_screen_pass",
              "structure_screen_pass", "combined_screen_pass"]
    for name in METRICS:
        fields.extend(["extension_first_quarter_" + name, "extension_last_quarter_" + name,
                       "extension_change_pct_" + name,
                       "original_last_to_extension_last_pct_" + name])
    for name in LOCAL_METRICS:
        fields.extend(["extension_first_quarter_" + name,
                       "extension_last_quarter_" + name,
                       "extension_change_" + name])
    write_csv(os.path.join(ROOT, "extension_stationarity.csv"), summaries, fields)
    write_csv(os.path.join(ROOT, "extension_structure_timeseries.csv"), structures,
              ["run_id", "source", "step"] + list(METRICS) + list(LOCAL_METRICS))
    write_csv(os.path.join(ROOT, "extension_thermo_timeseries.csv"), thermal,
              ["run_id", "step", "temperature_K", "density_g_cm3",
               "pressure_atm", "Pxx_atm", "Pyy_atm", "Pzz_atm", "Pxy_atm"])

    groups = defaultdict(list)
    for row in summaries:
        groups[(row["aim"], row["branches"], row["arm_beads"])].append(row)
    aggregate = []
    for key, rows in sorted(groups.items()):
        aggregate.append({"aim": key[0], "branches": key[1], "arm_beads": key[2],
                          "replicas": len(rows),
                          "structure_passes": sum(int(x["structure_screen_pass"]) for x in rows),
                          "temperature_passes": sum(int(x["temperature_screen_pass"]) for x in rows),
                          "local_geometry_passes": sum(int(x["local_geometry_screen_pass"]) for x in rows),
                          "combined_passes": sum(int(x["combined_screen_pass"]) for x in rows),
                          "mean_temperature_K": mean([x["extension_mean_temperature_K"] for x in rows])})
    write_csv(os.path.join(ROOT, "extension_architecture_summary.csv"), aggregate,
              ["aim", "branches", "arm_beads", "replicas", "structure_passes",
               "temperature_passes", "local_geometry_passes", "combined_passes",
               "mean_temperature_K"])
    print("Reviewed %d replicas: %d structure screens, %d temperature screens, %d combined." %
          (len(summaries), sum(int(x["structure_screen_pass"]) for x in summaries),
           sum(int(x["temperature_screen_pass"]) for x in summaries),
           sum(int(x["combined_screen_pass"]) for x in summaries)))
    print("Local bond/angle screen passes: %d." %
          sum(int(x["local_geometry_screen_pass"]) for x in summaries))
    print("Screens are diagnostics; they do not alone prove melt equilibration.")


if __name__ == "__main__":
    main()
