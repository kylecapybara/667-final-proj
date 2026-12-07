#!/usr/bin/env python3
"""Verify the Caviness pilot and export the Hencky-strain comparison."""

import csv
import io
import json
import tarfile
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from review import ATM_FS_TO_PA_S, MAX_SENSITIVITY

RESULTS = Path(__file__).resolve().parent / "results"
ARCHIVE = RESULTS / "extensional_pilot_data.tar.gz"
GROUPS = ("midpoint", "rate", "earlier", "size")
WINDOWS = {"early": (0.5, 1.0), "penultimate": (4.0, 4.5), "late": (4.5, 5.0)}
STYLE = {
    "linear": ("black", ":", "D", "Linear control"),
    "aim1_b04_a24": ("#2474a6", "-", "o", "Aim 1, four 24-bead arms"),
    "aim2_b04_a24": ("#bd3434", "--", "s", "Aim 2, four 24-bead arms"),
}


def member_data(archive, name):
    with archive.extractfile(name) as handle:
        return handle.read()


def numeric_table(archive, name, fields):
    data = np.loadtxt(io.BytesIO(member_data(archive, name)), ndmin=2)
    if data.shape[1] != fields or not np.isfinite(data).all():
        raise ValueError(f"Bad table in {name}")
    return data


def tension(pressure):
    return pressure[:, :2].mean(axis=1) - pressure[:, 2]


def verify_run(archive, result):
    key = result["key"]
    prefix = f"runs/{key}"
    flow = numeric_table(archive, prefix + "/flow_stress.dat", 16)
    base = numeric_table(archive, prefix + "/baseline_stress.dat", 5)
    strain = flow[:, 8]
    if flow[0, 0] not in (0, 100) or not np.all(np.diff(flow[:, 0]) == 100):
        raise ValueError(f"Incomplete step sequence for {key}")
    if not (4.994 <= strain[-1] <= 5.006):
        raise ValueError(f"Unexpected final Hencky strain for {key}")
    if not np.allclose(strain, flow[:, 0] * 10 * result["rate_fs"], rtol=0, atol=6e-5):
        raise ValueError(f"Incorrect strain history in {key}")
    if not np.allclose(flow[:, 9], 0.72, rtol=0, atol=0.001):
        raise ValueError(f"Unexpected density in {key}")

    sigma0 = tension(base[len(base) // 5:, 2:5]).mean()
    raw = tension(flow[:, 2:5]) * ATM_FS_TO_PA_S / result["rate_fs"]
    eta = raw - sigma0 * ATM_FS_TO_PA_S / result["rate_fs"]
    for label, (start, stop) in WINDOWS.items():
        mask = (strain >= start) & (strain < stop)
        observed = (raw[mask].mean(), eta[mask].mean())
        expected = (result[label]["raw"], result[label]["corrected"])
        if not np.allclose(observed, expected, rtol=1e-10, atol=1e-14):
            raise ValueError(f"Wrong {label} result in {key}")

    log = member_data(archive, prefix + "/log.uef")
    if b"on 16 procs" not in log or b"ERROR" in log or b"Dangerous builds = 0" not in log:
        raise ValueError(f"Unexpected LAMMPS log for {key}")
    return strain, eta


def tile_rg_correlations(archive, row):
    prefix = f"runs/{row['key']}/reequil."
    out = []
    for step in (0, 1325000, 2650000):
        with io.BytesIO(member_data(archive, f"{prefix}{step}.lammpstrj")) as stream:
            header = [stream.readline() for _ in range(9)]
            if int(header[1]) != step or header[8].split()[2:] != [
                b"id", b"mol", b"type", b"x", b"y", b"z", b"ix", b"iy", b"iz"
            ]:
                raise ValueError(f"Bad tiled-cell dump for {row['key']}, step {step}")
            bounds = np.array([line.split() for line in header[5:8]], dtype=float)
            atoms = np.loadtxt(stream, usecols=(1, 3, 4, 5, 6, 7, 8))
        if bounds.shape != (3, 2):
            raise ValueError("Expected an orthogonal equilibration cell")
        mol = atoms[:, 0].astype(int)
        size = row["chains"]
        counts = np.bincount(mol, minlength=size + 1)[1:]
        if len(counts) != size or not np.all(counts == row["beads_per_chain"]):
            raise ValueError("Unexpected chain sizes in equilibration snapshot")

        pos = atoms[:, 1:4] + atoms[:, 4:7] * (bounds[:, 1] - bounds[:, 0])
        centers = np.array([np.bincount(mol, weights=axis)[1:] / counts for axis in pos.T]).T
        offsets = pos - centers[mol - 1]
        rg = np.sqrt(np.bincount(mol, weights=np.sum(offsets ** 2, axis=1))[1:] / counts)
        tile_profiles = rg.reshape(8, 32)
        coefficients = np.corrcoef(tile_profiles)[np.triu_indices(8, 1)]
        if step == 0 and not np.all(coefficients > 0.9999):
            raise ValueError("Copy mapping is inconsistent with the tiled starting snapshot")
        out.append(dict(cell=row["cell"], steps=step, elapsed_ns=step * 1e-5,
                        mean_chain_Rg_A=rg.mean(), mean_copy_Rg_correlation=coefficients.mean(),
                        min_copy_Rg_correlation=coefficients.min(),
                        max_copy_Rg_correlation=coefficients.max()))
    return out


def write_csv(name, rows):
    with (RESULTS / name).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(pilot):
    runs = [row for group in GROUPS for row in pilot[group]]
    rows = []
    for run in runs:
        eta = {label: run[label]["corrected"] for label in WINDOWS}
        rows.append(dict(case=run["key"], condition=run["cell"], group=run["mode"],
                         replica=run["replica"], chains=run["chains"],
                         rate_per_s=run["rate_fs"] * 1e15,
                         sampled_hencky_end=run["hencky_last"],
                         eta_hencky_0p5_to_1_Pa_s=eta["early"],
                         eta_hencky_4_to_4p5_Pa_s=eta["penultimate"],
                         eta_hencky_4p5_to_5_Pa_s=eta["late"],
                         late_window_change_percent=100 * (eta["late"] / eta["penultimate"] - 1),
                         mean_temperature_K=run["mean_temperature_K"],
                         minimum_face_height_A=run["minimum_face_height_A"]))
    write_csv("pilot_run_metrics.csv", rows)

    midpoint = defaultdict(list)
    for run in pilot["midpoint"]:
        midpoint[run["cell"]].append(run)
    means = []
    for cell, cases in midpoint.items():
        if len(cases) != 3:
            raise ValueError(f"Expected three main-rate runs for {cell}")
        early = np.array([r["early"]["corrected"] for r in cases])
        late = np.array([r["late"]["corrected"] for r in cases])
        means.append(dict(condition=cell, n=len(late), early_mean_Pa_s=early.mean(),
                          early_replica_SD_Pa_s=early.std(ddof=1), late_mean_Pa_s=late.mean(),
                          late_replica_SD_Pa_s=late.std(ddof=1)))
    write_csv("midpoint_summary.csv", means)

    pairs = []
    for item in pilot["comparisons"]:
        differences = item["relative_changes"]
        row = dict(condition=item["cell"], replica=item["replica"], diagnostic=item["test"])
        for window, values in differences.items():
            for variant, delta in values.items():
                row[f"{window}_{variant}_change_percent"] = 100 * delta
        row["within_10_percent_screen"] = all(
            abs(delta) <= MAX_SENSITIVITY
            for values in differences.values() for delta in values.values()
        )
        if row["within_10_percent_screen"] != item["within_screen"]:
            raise ValueError("Stored screening decision disagrees with the signed changes")
        pairs.append(row)
    if all(row["within_10_percent_screen"] for row in pairs) != pilot["production_release"]:
        raise ValueError("Inconsistent production decision")
    write_csv("sensitivity_checks.csv", pairs)
    return midpoint


def plot_midpoint(midpoint, curves):
    edges = np.linspace(0, 5, 51)
    centers = (edges[:-1] + edges[1:]) / 2
    fig, ax = plt.subplots(figsize=(8.1, 4.75), layout="constrained")
    ax.axvspan(4.5, 5, color="0.90", alpha=0.7)
    ax.set_axisbelow(True)
    ax.grid(True, alpha=0.20)
    for i, (cell, (color, line, marker, label)) in enumerate(STYLE.items()):
        binned = []
        for run in midpoint[cell]:
            strain, eta = curves[run["key"]]
            n, _ = np.histogram(strain, bins=edges)
            summed, _ = np.histogram(strain, bins=edges, weights=eta)
            if np.any(n == 0):
                raise ValueError(f"Missing plot bins in {run['key']}")
            binned.append(summed / n)
        mean, sd = np.mean(binned, axis=0), np.std(binned, axis=0, ddof=1)
        ax.fill_between(centers, mean - sd, mean + sd, color=color, alpha=0.13, zorder=1)
        ax.plot(centers, mean, color=color, linestyle=line, alpha=0.5, linewidth=1.5, zorder=2)
        select = slice(i, None, 5)
        ax.scatter(centers[select], mean[select], marker=marker, c=color, s=27,
                   edgecolors="black", linewidths=0.7, label=label, zorder=3)
    ax.legend(frameon=True, loc="upper left")
    ax.set_xlim(0, 5)
    ax.set_xlabel(r"Hencky strain, $\epsilon_H$")
    ax.set_ylabel(r"Apparent extensional viscosity, $\eta_E^+$ (Pa·s)")
    fig.savefig(RESULTS / "extensional_viscosity_vs_hencky_strain.png", dpi=200)
    fig.savefig(RESULTS / "extensional_viscosity_vs_hencky_strain.pdf")
    plt.close(fig)


def main():
    with tarfile.open(ARCHIVE, "r:gz") as archive:
        pilot = json.loads(member_data(archive, "pilot_review.json"))
        if [len(pilot[g]) for g in GROUPS] != [9, 6, 3, 3]:
            raise ValueError("Expected 21 completed pilot and diagnostic cases")
        curves = {run["key"]: verify_run(archive, run) for group in GROUPS for run in pilot[group]}
        tile_results = [item for row in pilot["size"] for item in tile_rg_correlations(archive, row)]
    midpoint = summarize(pilot)
    write_csv("size_preparation_correlations.csv", tile_results)
    plot_midpoint(midpoint, curves)
    print("Reproduced the results of all 21 runs from archived stress and verified the screening decision.")


if __name__ == "__main__":
    main()
