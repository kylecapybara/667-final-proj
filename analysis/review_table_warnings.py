#!/usr/bin/env python3
"""Reproduce LAMMPS's tabulated force-versus-energy secant warning check."""
import csv
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[1]
SOURCES = [
    ("pair", PROJECT / "potentials" / "CG_CG.pot_new", "Nonbonded_AA"),
    ("bond", PROJECT / "potentials" / "pe4_bond_opls.txt", "Bonded_b1"),
]
review = []
for kind, source, section in SOURCES:
    rows = []
    for line in source.read_text().splitlines():
        fields = line.split()
        if len(fields) == 4 and fields[0].isdigit():
            rows.append((int(fields[0]), float(fields[1]), float(fields[2]), float(fields[3])))
    flagged = []
    for i in range(1, len(rows) - 1):
        index, radius, energy, force = rows[i]
        left = -(energy - rows[i - 1][2]) / (radius - rows[i - 1][1])
        right = -(rows[i + 1][2] - energy) / (rows[i + 1][1] - radius)
        warning = ((force < left and force < right) or
                   (force > left and force > right))
        if warning:
            flagged.append(index)
        review.append({"table": kind, "source": source.name, "section": section,
                       "row": index, "r": radius, "energy": energy, "force": force,
                       "left_energy_secant_force": left,
                       "right_energy_secant_force": right,
                       "secant_warning": int(warning)})
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    print("%s %s: reproduced %d secant flags among %d rows; SHA-256 %s" %
          (kind, section, len(flagged), len(rows), digest))
    print("flagged row indices and radii:",
          [(n, rows[n - 1][1]) for n in flagged])
    if kind == "pair":
        plateau = [i for i in flagged if rows[i - 1][3] == 11.415385]
        print("flat-core flags with tabulated force 11.415385:",
              len(plateau), "of", len(flagged),
              "(adjacent energy secants differ from the force by about 0.000005)")
out = ROOT / "table_warning_secant_review.csv"
with out.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(review[0]))
    writer.writeheader()
    writer.writerows(review)
print("Wrote", out)
