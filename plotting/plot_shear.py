#!/usr/bin/env python3
"""Plot replica-averaged, transient xy-shear viscosity by aim."""
import csv
import math
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parent
FIGURES = ROOT / "figures"
FIGURES.mkdir(exist_ok=True)


def rows(path):
    with path.open("r", newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    manifest = {row["run_id"]: row for row in rows(ROOT / "case_table.csv")}
    grouped = defaultdict(lambda: defaultdict(dict))
    for row in rows(ROOT / "shear_binned.csv"):
        meta = manifest[row["run_id"]]
        key = (meta["aim"], int(meta["branches"]), int(meta["arm_beads"]))
        strain = float(row["strain_mid"])
        grouped[key][strain][int(meta["replica"])] = float(row["eta_mean_Pa_s"])

    colors = {1: "#2474a6", 2: "#d17c00", 3: "#28834b", 4: "#bd3434"}
    styles = {8: "-", 24: "--"}
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharex=True, sharey=True)
    titles = {"aim1": "Aim 1: fixed total chain size",
              "aim2": "Aim 2: fixed backbone length"}

    for ax, aim in zip(axes, ("aim1", "aim2")):
        ax.axvspan(8.0, 10.0, color="0.90", zorder=0)
        ax.axvline(8.0, color="0.35", linewidth=0.9, linestyle=":", zorder=1)
        for key in sorted(k for k in grouped if k[0] == aim):
            _, branches, arm = key
            strain_map = grouped[key]
            xs = sorted(strain_map)
            means, sds = [], []
            for x in xs:
                values = list(strain_map[x].values())
                mean = sum(values) / float(len(values))
                sd = (math.sqrt(sum((v - mean) ** 2 for v in values) /
                                float(len(values) - 1)) if len(values) > 1 else 0.0)
                means.append(mean)
                sds.append(sd)
            ax.plot(xs, means, color=colors[branches], linestyle=styles[arm],
                    linewidth=1.6, zorder=3)
            ax.fill_between(xs, [m - s for m, s in zip(means, sds)],
                            [m + s for m, s in zip(means, sds)],
                            color=colors[branches], alpha=0.11, linewidth=0, zorder=2)

        control = grouped.get(("shared_linear_control", 0, 0))
        if control:
            xs = sorted(control)
            means, sds = [], []
            for x in xs:
                values = list(control[x].values())
                mean = sum(values) / float(len(values))
                sd = (math.sqrt(sum((v - mean) ** 2 for v in values) /
                                float(len(values) - 1)) if len(values) > 1 else 0.0)
                means.append(mean)
                sds.append(sd)
            ax.plot(xs, means, color="black", linestyle=":", linewidth=1.8, zorder=4)
            ax.fill_between(xs, [m - s for m, s in zip(means, sds)],
                            [m + s for m, s in zip(means, sds)],
                            color="black", alpha=0.08, linewidth=0, zorder=2)

        ax.set_title(titles[aim])
        ax.set_xlim(0, 10)
        ax.set_xlabel("Accumulated shear strain")
        ax.grid(True, color="0.90", linewidth=0.7, zorder=0)
        ax.text(8.1, 0.97, "final 2 strain", transform=ax.get_xaxis_transform(),
                ha="left", va="top", fontsize=9, color="0.25")

    axes[0].set_ylabel("Transient viscosity, η (Pa·s)")
    handles = [Line2D([0], [0], color=colors[b], linewidth=2,
                      label="%d branch point%s" % (b, "" if b == 1 else "s"))
               for b in range(1, 5)]
    handles += [Line2D([0], [0], color="0.25", linestyle=styles[8],
                       label="8-bead arms"),
                Line2D([0], [0], color="0.25", linestyle=styles[24],
                       label="24-bead arms"),
                Line2D([0], [0], color="black", linestyle=":",
                       label="Linear control")]
    fig.suptitle("Branching xy-shear responses at 1.488 × 10⁹ s⁻¹\n"
                 "Lines show replica means; bands show between-replica SD. "
                 "Only 7/51 runs pass the final-window drift screen.", y=0.99)
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.88),
               ncol=4, frameon=True)
    fig.tight_layout(rect=(0.04, 0.04, 0.99, 0.79))
    fig.savefig(FIGURES / "shear_transient_viscosity.png", dpi=220,
                bbox_inches="tight")
    fig.savefig(FIGURES / "shear_transient_viscosity.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
