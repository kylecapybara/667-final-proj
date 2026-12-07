#!/usr/bin/env python3
"""Plot final-structure Rg and inter-chain contacts for the matched 192-bead aim1 runs."""
import csv
import re
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
SUMMARY = HERE / "data" / "topology_summary_rows.csv"

rg = defaultdict(list)
contacts = defaultdict(list)
linear_rg, linear_c = [], []
for row in csv.DictReader(open(SUMMARY)):
    name = row["run"]
    per_bead = float(row["interchain_contacts_per_chain"]) / float(row["beads_per_chain"])
    if name.startswith("midpoint-linear"):
        linear_rg.append(float(row["Rg_mean_A"]))
        linear_c.append(per_bead)
        continue
    m = re.search(r"aim1_b(\d\d)_a(\d\d)", name)
    if not m or int(row["beads_per_chain"]) != 192:
        continue
    nb, arm = int(m.group(1)), int(m.group(2))
    rg[(arm, nb)].append(float(row["Rg_mean_A"]))
    contacts[(arm, nb)].append(per_bead)

STYLE = {8: ("#2474a6", "-", "o"), 24: ("#bd3434", "--", "s")}

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.2), constrained_layout=True)

for arm in (8, 24):
    color, ls, marker = STYLE[arm]
    nbs = sorted({nb for (a, nb) in rg if a == arm})
    x = [0] + nbs
    y_rg = [np.mean(linear_rg)] + [np.mean(rg[(arm, nb)]) for nb in nbs]
    e_rg = [np.std(linear_rg, ddof=1)] + [np.std(rg[(arm, nb)], ddof=1) for nb in nbs]
    y_c = [np.mean(linear_c)] + [np.mean(contacts[(arm, nb)]) for nb in nbs]
    e_c = [np.std(linear_c, ddof=1)] + [np.std(contacts[(arm, nb)], ddof=1) for nb in nbs]
    label = f"{arm}-bead arms"
    ax1.errorbar(x, y_rg, yerr=e_rg, color=color, ls=ls, marker=marker, capsize=3, label=label)
    ax2.errorbar(x, y_c, yerr=e_c, color=color, ls=ls, marker=marker, capsize=3, label=label)

for ax in (ax1, ax2):
    ax.set_xlabel("Branch points per chain")
    ax.set_xticks([0, 1, 2, 3, 4])
    ax.grid(alpha=0.3)
    ax.legend(frameon=False)

ax1.set_ylabel(r"$R_g$ at Hencky strain 5 (Å)")
ax2.set_ylabel("Inter-chain bead contacts per bead")
ax1.set_title("(a)", loc="left")
ax2.set_title("(b)", loc="left")

for ext in ("png", "pdf"):
    out = HERE / "plots" / f"topology_matched_192bead.{ext}"
    fig.savefig(out, dpi=200)
    print("wrote", out)
