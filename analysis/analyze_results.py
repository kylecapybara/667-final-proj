#!/usr/bin/env python3
"""Baseline-correct flow stress and screen strain-5 candidate plateaus."""

from pathlib import Path
import csv
import math


ROOT = Path(__file__).resolve().parent
DT_FS = 20.0
ATM_FS_TO_PA_S = 1.01325e-10


def read_ave_time(path):
    rows = []
    with path.open() as stream:
        for line in stream:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            values = [float(value) for value in line.split()]
            if len(values) < 8:
                raise ValueError(f"Expected timestep, T, and six pressure components in {path}: {line}")
            rows.append(values)
    return rows


def tensile_difference(row):
    # LAMMPS pressure is positive in compression; negate for tensile-positive stress.
    pxx, pyy, pzz = row[2], row[3], row[4]
    return -(pzz - 0.5 * (pxx + pyy))


def mean(values):
    return sum(values) / len(values) if values else math.nan


def linear_drift_pct(rows, window_width=0.5):
    """Fit eta vs strain and report fitted change across the final window."""
    if len(rows) < 2:
        return math.nan
    xs = [row[0] for row in rows]
    ys = [row[4] for row in rows]
    xbar = mean(xs)
    ybar = mean(ys)
    denominator = sum((x - xbar) ** 2 for x in xs)
    if denominator == 0 or ybar == 0:
        return math.nan
    slope = sum((x - xbar) * (y - ybar) for x, y in zip(xs, ys)) / denominator
    return 100.0 * abs(slope * window_width) / abs(ybar)


def main():
    with (ROOT / "case_table.csv").open(newline="") as stream:
        cases = list(csv.DictReader(stream))

    summary = []
    for case in cases:
        case_id = case["case_id"]
        case_dir = ROOT / "runs" / case_id
        flow_path = case_dir / "flow_stress.dat"
        baseline_path = case_dir / "baseline_stress.dat"
        if not flow_path.exists() or not baseline_path.exists():
            continue
        baseline = read_ave_time(baseline_path)
        flow = read_ave_time(flow_path)
        baseline_mean = mean([tensile_difference(row) for row in baseline])
        rate = float(case["rate_fs-1"])
        trajectory = []
        for row in flow:
            strain = rate * DT_FS * row[0]
            tensile = tensile_difference(row)
            corrected = tensile - baseline_mean
            eta_atm_fs = corrected / rate
            trajectory.append((strain, row[1], tensile, corrected, eta_atm_fs))

        with (case_dir / "viscosity_timeseries.csv").open("w", newline="") as out:
            writer = csv.writer(out)
            writer.writerow(["hencky_strain", "temperature_K", "tensile_stress_atm", "baseline_corrected_stress_atm", "eta_atm_fs", "eta_Pa_s"])
            for strain, temp, tensile, corrected, eta in trajectory:
                writer.writerow([f"{strain:.10g}", f"{temp:.8g}", f"{tensile:.10g}", f"{corrected:.10g}", f"{eta:.10g}", f"{eta * ATM_FS_TO_PA_S:.10g}"])

        low = [row for row in trajectory if 4.0 <= row[0] < 4.5]
        high = [row for row in trajectory if 4.5 <= row[0] <= 5.0]
        low_eta = mean([row[4] for row in low])
        high_eta = mean([row[4] for row in high])
        plateau_drift_pct = linear_drift_pct(high)
        final_window = high or trajectory[-max(1, len(trajectory) // 10):]
        final_t = mean([row[1] for row in final_window])
        max_abs_t_deviation = max((abs(row[1] - 500.0) for row in final_window), default=math.nan)
        max_strain = max((row[0] for row in trajectory), default=math.nan)
        candidate = case["candidate_for_steady_state"] == "yes"
        temperature_screen = math.isfinite(final_t) and abs(final_t - 500.0) <= 5.0
        viscosity_screen = math.isfinite(plateau_drift_pct) and plateau_drift_pct <= 5.0 and high_eta > 0.0
        summary.append({
            "case_id": case_id,
            "method": case["method"],
            "candidate_for_steady_state": case["candidate_for_steady_state"],
            "target_strain": case["target_strain"],
            "max_observed_strain": f"{max_strain:.8g}",
            "baseline_tensile_stress_atm": f"{baseline_mean:.10g}",
            "mean_eta_strain4_0_to4_5_atm_fs": f"{low_eta:.10g}" if low else "",
            "mean_eta_strain4_5_to5_0_atm_fs": f"{high_eta:.10g}" if high else "",
            "final_window_linear_drift_pct_4p5_to5": f"{plateau_drift_pct:.8g}" if math.isfinite(plateau_drift_pct) else "",
            "final_window_mean_temperature_K": f"{final_t:.8g}" if math.isfinite(final_t) else "",
            "final_window_max_abs_temperature_deviation_K": f"{max_abs_t_deviation:.8g}" if math.isfinite(max_abs_t_deviation) else "",
            "temperature_screen_pass_mean_within5K": "yes" if candidate and temperature_screen else ("no" if candidate else "not_applicable"),
            "preliminary_viscosity_plateau_screen_pass": "yes" if candidate and viscosity_screen else ("no" if candidate else "not_applicable"),
        })

    if summary:
        with (ROOT / "suite_summary.csv").open("w", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=list(summary[0]))
            writer.writeheader()
            writer.writerows(summary)
        print(f"Wrote {ROOT / 'suite_summary.csv'} for {len(summary)} completed cases")
    else:
        print("No completed cases with both baseline_stress.dat and flow_stress.dat were found")


if __name__ == "__main__":
    main()
