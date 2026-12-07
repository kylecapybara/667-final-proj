#!/usr/bin/env python3
"""Quantify the supplied pair-table force column against dE/dr without editing it."""
import csv
import hashlib
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parents[1] / "potentials" / "CG_CG.pot_new"
OUTPUT = ROOT / "pair_table_derivative_review.csv"
rows = []
for line in SOURCE.read_text().splitlines():
    fields = line.split()
    if len(fields) == 4 and fields[0].isdigit():
        rows.append((int(fields[0]), float(fields[1]), float(fields[2]), float(fields[3])))
review = []
for i, (index, radius, energy, force) in enumerate(rows):
    if i == 0:
        dedr = (rows[i + 1][2] - energy) / (rows[i + 1][1] - radius)
    elif i == len(rows) - 1:
        dedr = (energy - rows[i - 1][2]) / (radius - rows[i - 1][1])
    else:
        dedr = (rows[i + 1][2] - rows[i - 1][2]) / (rows[i + 1][1] - rows[i - 1][1])
    mismatch = abs(force + dedr)
    relative = mismatch / max(abs(force), abs(dedr), 1e-12)
    review.append({"row": index, "r_A": radius, "energy_kcal_mol": energy,
                   "force_kcal_mol_A": force, "minus_dEdr_kcal_mol_A": -dedr,
                   "absolute_difference": mismatch, "relative_difference": relative})
with OUTPUT.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(review[0]))
    writer.writeheader()
    writer.writerows(review)
digest = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
tail = review[-36:]
print("source_sha256", digest)
print("table_points", len(review), "tail_points_reviewed", len(tail))
print("tail_max_absolute_difference", max(x["absolute_difference"] for x in tail))
print("tail_max_relative_difference", max(x["relative_difference"] for x in tail))
print("all_max_absolute_difference", max(x["absolute_difference"] for x in review))
print("output", OUTPUT)
