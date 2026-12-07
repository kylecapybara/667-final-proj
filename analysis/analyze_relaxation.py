#!/usr/bin/env python3
"""Summarize thermo and chain dimensions from the Caviness relaxation outputs."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parent
THERMO = ROOT / "log.full.36194456.lammps"
DUMP = ROOT / "dump.relax.lammpstrj"
NCHAINS = 32
NBEADS = 192
NBACKBONE = 176
FULL_STAGE_START = 110_798
FULL_STAGE_STEPS = 1_325_213
FULL_STAGE_END = FULL_STAGE_START + FULL_STAGE_STEPS
SEPARATIONS = (1, 2, 4, 8, 16, 32, 64, 128)


def read_thermo():
    rows = []
    active = False
    for line in THERMO.read_text(errors="replace").splitlines():
        fields = line.split()
        if fields[:2] == ["Step", "Temp"]:
            active = True
            continue
        if active:
            if not fields or not fields[0].lstrip("+-").isdigit():
                active = False
                continue
            if len(fields) >= 11:
                rows.append(dict(zip(
                    ("step", "temp", "pe", "ke", "etotal", "press", "density",
                     "pxx", "pyy", "pzz", "cpu"),
                    map(float, fields[:11]),
                )))
    return rows


def mean_sd(vals):
    if not vals:
        return None, None
    mean = sum(vals) / len(vals)
    sd = math.sqrt(sum((x - mean) ** 2 for x in vals) / max(1, len(vals) - 1))
    return mean, sd


def chunks(seq, n):
    for start in range(0, len(seq), n):
        yield seq[start:start + n]


def frame_iter():
    with DUMP.open() as f:
        while True:
            line = f.readline()
            if not line:
                return
            if line.strip() != "ITEM: TIMESTEP":
                raise ValueError(f"Unexpected dump header: {line!r}")
            step = int(f.readline())
            if f.readline().strip() != "ITEM: NUMBER OF ATOMS":
                raise ValueError("Missing atom-count header")
            n = int(f.readline())
            if not f.readline().startswith("ITEM: BOX BOUNDS"):
                raise ValueError("Missing box header")
            bounds = [list(map(float, f.readline().split()[:2])) for _ in range(3)]
            lengths = [hi - lo for lo, hi in bounds]
            header = f.readline().split()[2:]
            ix = {name: i for i, name in enumerate(header)}
            coords = {}
            mols = {}
            for _ in range(n):
                a = f.readline().split()
                atom_id = int(a[ix["id"]])
                mol = int(a[ix["mol"]])
                xyz = [float(a[ix[k]]) + int(a[ix["i" + k]]) * lengths[d]
                       for d, k in enumerate(("x", "y", "z"))]
                coords[atom_id] = xyz
                mols[atom_id] = mol
            yield step, coords, mols


def structure_for_frame(coords, mols):
    per_chain = []
    r2_over_s = {s: [] for s in SEPARATIONS}
    for mol in range(1, NCHAINS + 1):
        ids = sorted(atom_id for atom_id, m in mols.items() if m == mol)
        if len(ids) != NBEADS:
            raise ValueError(f"Molecule {mol} has {len(ids)} beads")
        xyz = [coords[a] for a in ids]
        center = [sum(p[d] for p in xyz) / NBEADS for d in range(3)]
        rg2 = sum(sum((p[d] - center[d]) ** 2 for d in range(3)) for p in xyz) / NBEADS
        ree2 = sum((coords[ids[NBACKBONE - 1]][d] - coords[ids[0]][d]) ** 2
                   for d in range(3))
        per_chain.append((math.sqrt(rg2), math.sqrt(ree2)))
        backbone = [coords[a] for a in ids[:NBACKBONE]]
        for s in SEPARATIONS:
            mean_r2 = sum(sum((backbone[i + s][d] - backbone[i][d]) ** 2
                              for d in range(3))
                          for i in range(NBACKBONE - s)) / (NBACKBONE - s)
            r2_over_s[s].append(mean_r2 / s)
    return per_chain, {s: sum(v) / len(v) for s, v in r2_over_s.items()}


def main():
    thermo = read_thermo()
    stage = [r for r in thermo if FULL_STAGE_START <= r["step"] <= FULL_STAGE_END]
    if not stage:
        raise RuntimeError("No thermo rows found in the full-potential stage")
    half = len(stage) // 2
    thermo_summary = {}
    for label, rows in (("first_half", stage[:half]), ("second_half", stage[half:]),
                        ("all", stage)):
        thermo_summary[label] = {
            name: dict(zip(("mean", "sd"), mean_sd([r[name] for r in rows])))
            for name in ("temp", "pe", "press", "density", "pxx", "pyy", "pzz")
        }
    csv_path = ROOT / "structure_timeseries.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("step", "rg_mean_A", "rg_sd_chains_A", "ree_backbone_mean_A",
                         "ree_backbone_sd_chains_A"))
        r2_series = []
        for step, coords, mols in frame_iter():
            if step < FULL_STAGE_START:
                continue
            chain, r2_s = structure_for_frame(coords, mols)
            rg_m, rg_sd = mean_sd([v[0] for v in chain])
            ree_m, ree_sd = mean_sd([v[1] for v in chain])
            writer.writerow((step, rg_m, rg_sd, ree_m, ree_sd))
            r2_series.append((step, r2_s))
    with csv_path.open() as f:
        reader = csv.DictReader(f)
        structs = list(reader)
    n = len(structs)
    quarters = {
        "first_quarter": structs[:max(1, n // 4)],
        "second_quarter": structs[max(1, n // 4):max(2, n // 2)],
        "third_quarter": structs[max(2, n // 2):max(3, 3 * n // 4)],
        "last_quarter": structs[max(3, 3 * n // 4):],
    }
    struct_summary = {}
    for label, rows in quarters.items():
        struct_summary[label] = {
            name: dict(zip(("mean", "sd"), mean_sd([float(r[name]) for r in rows])))
            for name in ("rg_mean_A", "ree_backbone_mean_A")
        }
    n_r2 = len(r2_series)
    r2_quarters = {
        "first_quarter": r2_series[:max(1, n_r2 // 4)],
        "last_quarter": r2_series[max(3, 3 * n_r2 // 4):],
    }
    internal_distance = {}
    for label, rows in r2_quarters.items():
        internal_distance[label] = {
            str(s): sum(r2[s] for _, r2 in rows) / len(rows)
            for s in SEPARATIONS
        }
    output = {
        "job_id": 36194456,
        "full_stage_step_range": [FULL_STAGE_START, FULL_STAGE_END],
        "thermo_rows_full_stage": len(stage),
        "trajectory_frames_full_stage": n,
        "thermo": thermo_summary,
        "structure": struct_summary,
        "backbone_internal_R2_over_s_A2": internal_distance,
        "limitations": [
            "Single 32-chain realization; chain-to-chain SD is not replica uncertainty.",
            "Stationarity checks compare blocks and do not establish full polymer equilibration.",
            "Backbone end-to-end distance uses the first 176 atom IDs per chain from the builder's documented layout.",
        ],
    }
    out = ROOT / "relaxation_summary.json"
    out.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
