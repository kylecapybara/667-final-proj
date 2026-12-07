#!/usr/bin/env python3
"""Summarize matched-physical-time 20 fs and 10 fs temperature diagnostics."""
import csv
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent
rows = []
with (ROOT / "thermostat_diagnostic_manifest.csv").open(newline="") as f:
    manifest = list(csv.DictReader(f))
for item in manifest:
    path = ROOT / "thermostat_cases" / item["case"] / "temperature_blocks.dat"
    samples = []
    for line in path.read_text().splitlines():
        fields = line.split()
        if len(fields) >= 2:
            try:
                samples.append((int(float(fields[0])), float(fields[1])))
            except ValueError:
                pass
    values = [t for _, t in samples]
    if len(values) < 80:
        raise RuntimeError(f"{item['case']} has only {len(values)} blocks")
    half = len(values) // 2
    decile = max(1, len(values) // 10)
    first50 = values[:50]
    rows.append({
        "case": item["case"], "source_run": item["source_run"],
        "timestep_fs": int(item["timestep_fs"]), "blocks": len(values),
        "mean_temperature_K": statistics.mean(values),
        "block_sd_K": statistics.stdev(values),
        "first_5ns_mean_K": statistics.mean(first50),
        "last_5ns_mean_K": statistics.mean(values[-50:]),
        "first_half_mean_K": statistics.mean(values[:half]),
        "second_half_mean_K": statistics.mean(values[half:]),
        "first_decile_mean_K": statistics.mean(values[:decile]),
        "last_decile_mean_K": statistics.mean(values[-decile:]),
        "first_to_last_decile_change_K":
            statistics.mean(values[-decile:]) - statistics.mean(values[:decile]),
        "first_step": samples[0][0], "last_step": samples[-1][0],
    })
out = ROOT / "temperature_diagnostic_summary.csv"
with out.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
for row in rows:
    print("%s dt=%d fs: mean %.2f K, matched first 5 ns %.2f K, last 5 ns %.2f K, 10 ns mean %.2f K" %
          (row["case"], row["timestep_fs"], row["mean_temperature_K"],
           row["first_5ns_mean_K"], row["last_5ns_mean_K"],
           row["mean_temperature_K"]))
print("Wrote", out)
