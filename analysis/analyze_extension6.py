#!/usr/bin/env python
"""Review the sixth balanced continuation against its own time trend."""
import csv
import os
from collections import defaultdict

import analyze_extension as base

ROOT = base.ROOT
METRICS = base.METRICS
LOCAL_METRICS = base.LOCAL_METRICS


def previous_rows():
    f = base.csv_file(os.path.join(ROOT, "extension5_stationarity.csv"))
    try:
        return {row["run_id"]: row for row in csv.DictReader(f)}
    finally:
        f.close()


def analyze_one(row, previous):
    run_id = row["run_id"]
    nbackbone = int(row["backbone_beads"])
    old_case = os.path.join(base.RUNS_ROOT, run_id)
    bonds, angles = base.topology_terms(os.path.join(old_case, "branched.data"))
    new_case = os.path.join(ROOT, "extension6_cases", run_id)
    new_dump = os.path.join(new_case, "dump.extension6.lammpstrj")
    new_all, new_series = base.metrics_from_dump(
        new_dump, nbackbone, bonds, angles, source="extension6")
    if len(new_all) < 8:
        raise ValueError("%s has too few sixth-extension frames: %d" %
                         (run_id, len(new_all)))
    q = max(1, len(new_all) // 4)
    new_first = base.average_window(new_all[:q])
    new_last = base.average_window(new_all[-q:])
    within_change = base.relative_changes(new_first, new_last)
    prior = previous[run_id]
    prior_last = {name: float(prior["extension5_last_quarter_" + name])
                  for name in METRICS}
    prior_to_final = {name: 100.0 * (new_last[name] / prior_last[name] - 1.0)
                      for name in METRICS}

    thermal = base.thermo_rows(new_case, run_id, "log.extension6.*.lammps")
    if not thermal:
        raise ValueError("%s has no parseable sixth-extension thermo rows" % run_id)
    tq = max(1, len(thermal) // 10)
    t_first = base.mean([x["temperature_K"] for x in thermal[:tq]])
    t_last = base.mean([x["temperature_K"] for x in thermal[-tq:]])
    t_mean = base.mean([x["temperature_K"] for x in thermal])
    density_mean = base.mean([x["density_g_cm3"] for x in thermal])
    pressure = {name: base.mean([x[name] for x in thermal])
                for name in ("pressure_atm", "Pxx_atm", "Pyy_atm",
                             "Pzz_atm", "Pxy_atm")}
    temp_pass = (abs(t_last - t_first) <= base.TEMP_TREND_TOL_K and
                 abs(t_mean - 500.0) <= base.TEMP_TARGET_TOL_K)
    structure_pass = all(abs(within_change[name]) <= base.STRUCTURE_TOL_PCT
                         for name in METRICS)
    local_change = {name: new_last[name] - new_first[name]
                    for name in LOCAL_METRICS}
    local_pass = (abs(local_change["mean_bond_length_A"]) <= 0.02 and
                  abs(local_change["sd_bond_length_A"]) <= 0.02 and
                  abs(local_change["mean_angle_deg"]) <= 1.0 and
                  abs(local_change["sd_angle_deg"]) <= 2.0)
    out = {"run_id": run_id, "aim": row["aim"], "branches": row["branches"],
           "arm_beads": row["arm_beads"], "replica": row["replica"],
           "extension6_frames": len(new_all),
           "extension6_mean_temperature_K": t_mean,
           "extension6_first_decile_temperature_K": t_first,
           "extension6_last_decile_temperature_K": t_last,
           "temperature_change_K": t_last - t_first,
           "extension6_mean_density_g_cm3": density_mean,
           "local_geometry_screen_pass": int(local_pass),
           "temperature_screen_pass": int(temp_pass),
           "structure_screen_pass": int(structure_pass),
           "combined_screen_pass": int(temp_pass and structure_pass and local_pass)}
    out.update(pressure)
    for name in METRICS:
        out["extension6_first_quarter_" + name] = new_first[name]
        out["extension6_last_quarter_" + name] = new_last[name]
        out["extension6_change_pct_" + name] = within_change[name]
        out["extension5_last_to_extension6_last_pct_" + name] = prior_to_final[name]
    for name in LOCAL_METRICS:
        out["extension6_first_quarter_" + name] = new_first[name]
        out["extension6_last_quarter_" + name] = new_last[name]
        out["extension6_change_" + name] = local_change[name]
    series = []
    for item in new_series:
        entry = {"run_id": run_id, "source": "extension6", "step": item["step"]}
        for name in METRICS + LOCAL_METRICS:
            entry[name] = item[name]
        series.append(entry)
    return out, series, thermal


def main():
    manifest = base.manifest_rows()
    previous = previous_rows()
    summaries, structures, thermal = [], [], []
    for row in manifest:
        summary, structure_rows, thermo = analyze_one(row, previous)
        summaries.append(summary)
        structures.extend(structure_rows)
        thermal.extend(thermo)
    fields = ["run_id", "aim", "branches", "arm_beads", "replica",
              "extension6_frames", "extension6_mean_temperature_K",
              "extension6_first_decile_temperature_K",
              "extension6_last_decile_temperature_K", "temperature_change_K",
              "extension6_mean_density_g_cm3", "pressure_atm", "Pxx_atm",
              "Pyy_atm", "Pzz_atm", "Pxy_atm", "local_geometry_screen_pass",
              "temperature_screen_pass", "structure_screen_pass", "combined_screen_pass"]
    for name in METRICS:
        fields.extend(["extension6_first_quarter_" + name,
                       "extension6_last_quarter_" + name,
                       "extension6_change_pct_" + name,
                       "extension5_last_to_extension6_last_pct_" + name])
    for name in LOCAL_METRICS:
        fields.extend(["extension6_first_quarter_" + name,
                       "extension6_last_quarter_" + name,
                       "extension6_change_" + name])
    base.write_csv(os.path.join(ROOT, "extension6_stationarity.csv"), summaries, fields)
    base.write_csv(os.path.join(ROOT, "extension6_structure_timeseries.csv"), structures,
                   ["run_id", "source", "step"] + list(METRICS) + list(LOCAL_METRICS))
    base.write_csv(os.path.join(ROOT, "extension6_thermo_timeseries.csv"), thermal,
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
                          "mean_temperature_K": base.mean(
                              [x["extension6_mean_temperature_K"] for x in rows])})
    base.write_csv(os.path.join(ROOT, "extension6_architecture_summary.csv"), aggregate,
                   ["aim", "branches", "arm_beads", "replicas", "structure_passes",
                    "temperature_passes", "local_geometry_passes", "combined_passes",
                    "mean_temperature_K"])
    print("Reviewed %d replicas: %d structure, %d temperature, %d combined screens passed." %
          (len(summaries), sum(int(x["structure_screen_pass"]) for x in summaries),
           sum(int(x["temperature_screen_pass"]) for x in summaries),
           sum(int(x["combined_screen_pass"]) for x in summaries)))


if __name__ == "__main__":
    main()
