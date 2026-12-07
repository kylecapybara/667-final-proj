#!/usr/bin/env python
"""Extract compact flow and chain-size series from the Caviness matrix runs.

Compatible with the Python 2.7 runtime available beside the Caviness LAMMPS build.
Run this from the architecture_matrix_8 directory, passing the runs/ directory.
"""

import csv
import glob
import math
import os
import re
import sys

CASES = [
    ("cg4_arch_b01_a08", 1, 8),
    ("cg4_arch_b01_a24", 1, 24),
    ("cg4_arch_b02_a08", 2, 8),
    ("cg4_arch_b02_a24", 2, 24),
    ("cg4_arch_b03_a08", 3, 8),
    ("cg4_arch_b03_a24", 3, 24),
    ("cg4_arch_b04_a08", 4, 8),
    ("cg4_arch_b04_a24", 4, 24),
]
NCHAINS = 32
NBEADS = 192
RATE_FS = 5.0e-6
ATM_FS_TO_PA_S = 1.01325e-10
BIN_WIDTH = 0.05


def numeric_rows(path):
    rows = []
    f = open(path)
    for line in f:
        fields = line.split()
        if fields and fields[0].isdigit():
            rows.append([float(x) for x in fields])
    f.close()
    return rows


def read_flow_boxes(path):
    boxes = {}
    active = False
    f = open(path)
    for line in f:
        if line.startswith("Step c_flow_temp"):
            active = True
            continue
        if not active:
            continue
        fields = line.split()
        if len(fields) == 12 and fields[0].isdigit():
            values = [float(x) for x in fields]
            boxes[int(values[0])] = (values[1], values[2], values[3], values[4],
                                      values[9], values[10], values[11])
    f.close()
    return boxes


def tensile(pxx, pyy, pzz):
    return -(pzz - 0.5 * (pxx + pyy))


def viscosity_data(case_dir, branch_points, arm_length):
    log_path = glob.glob(os.path.join(case_dir, "log.[0-9]*.lammps"))[0]
    boxes = read_flow_boxes(log_path)
    steps = sorted(boxes)
    initial_lz = boxes[steps[0]][6]
    baseline = numeric_rows(os.path.join(case_dir, "baseline_stress.dat"))
    base_sigma = sum(tensile(r[2], r[3], r[4]) for r in baseline) / len(baseline)
    flow = numeric_rows(os.path.join(case_dir, "extension_stress.dat"))
    raw = []
    bins = {}
    for r in flow:
        step = int(r[0])
        if step not in boxes:
            continue
        temp, pxx, pyy, pzz, lx, ly, lz = boxes[step]
        strain = math.log(lz / initial_lz)
        delta_sigma = tensile(r[2], r[3], r[4]) - base_sigma
        eta = delta_sigma / RATE_FS * ATM_FS_TO_PA_S
        raw.append((case_dir, branch_points, arm_length, step, strain, temp, eta))
        index = int(math.floor(strain / BIN_WIDTH))
        bins.setdefault(index, []).append((strain, eta))
    binned = []
    for index in sorted(bins):
        group = bins[index]
        binned.append((case_dir, branch_points, arm_length,
                       sum(x[0] for x in group) / len(group),
                       sum(x[1] for x in group) / len(group), len(group)))
    return raw, binned


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: extract_matrix_data.py RUNS_DIR OUTPUT_DIR")
    runs_dir, out_dir = sys.argv[1:]
    if not os.path.isdir(out_dir):
        os.makedirs(out_dir)
    raw_rows, bin_rows, rg_rows = [], [], []
    for name, branches, arm in CASES:
        case_dir = os.path.join(runs_dir, name)
        raw, binned = viscosity_data(case_dir, branches, arm)
        raw_rows.extend(raw)
        bin_rows.extend(binned)
        dump = os.path.join(case_dir, "extension.lammpstrj")
        # Use the first trajectory frame as the undeformed box reference.
        # The extension dump starts at the first flow step.
        initial_lz = None
        # Read a single frame to obtain its box length, then parse the series.
        f = open(dump)
        f.readline(); f.readline(); f.readline(); f.readline(); f.readline()
        b = [map(float, f.readline().split()[:2]) for i in range(3)]
        initial_lz = b[2][1] - b[2][0]
        f.close()
        for step, strain, mean, sd, sem in frame_rows_with_reference(dump, initial_lz):
            rg_rows.append((name, branches, arm, step, strain, mean, sd, sem))
    with open(os.path.join(out_dir, "viscosity_raw.csv"), "wb") as f:
        w = csv.writer(f)
        w.writerow(("case", "branch_points", "arm_beads", "step", "hencky_strain_z",
                    "temperature_K", "transient_viscosity_Pa_s"))
        w.writerows(raw_rows)
    with open(os.path.join(out_dir, "viscosity_binned.csv"), "wb") as f:
        w = csv.writer(f)
        w.writerow(("case", "branch_points", "arm_beads", "hencky_strain_z",
                    "mean_transient_viscosity_Pa_s", "samples"))
        w.writerows(bin_rows)
    with open(os.path.join(out_dir, "rg_timeseries.csv"), "wb") as f:
        w = csv.writer(f)
        w.writerow(("case", "branch_points", "arm_beads", "step", "hencky_strain_z",
                    "mean_Rg_A", "chain_to_chain_sd_Rg_A", "sem_across_chains_A"))
        w.writerows(rg_rows)


def frame_rows_with_reference(path, initial_lz):
    f = open(path)
    rows = []
    while True:
        line = f.readline()
        if not line:
            break
        if line.strip() != "ITEM: TIMESTEP":
            raise ValueError("Bad timestep header in " + path)
        step = int(f.readline())
        if f.readline().strip() != "ITEM: NUMBER OF ATOMS":
            raise ValueError("Bad atom-count header in " + path)
        count = int(f.readline())
        f.readline()
        bounds = [map(float, f.readline().split()[:2]) for i in range(3)]
        lengths = [b[1] - b[0] for b in bounds]
        columns = f.readline().split()[2:]
        col = dict((name, i) for i, name in enumerate(columns))
        chains = [[] for i in range(NCHAINS)]
        for i in range(count):
            fields = f.readline().split()
            molecule = int(fields[col["mol"]]) - 1
            xyz = [float(fields[col[k]]) + int(fields[col["i" + k]]) * lengths[d]
                   for d, k in enumerate(("x", "y", "z"))]
            chains[molecule].append(xyz)
        rg = []
        for xyz in chains:
            center = [sum(p[d] for p in xyz) / float(NBEADS) for d in range(3)]
            rg2 = sum(sum((p[d] - center[d]) ** 2 for d in range(3)) for p in xyz) / float(NBEADS)
            rg.append(math.sqrt(rg2))
        mean = sum(rg) / float(len(rg))
        sd = math.sqrt(sum((x - mean) ** 2 for x in rg) / float(len(rg) - 1))
        rows.append((step, math.log(lengths[2] / initial_lz), mean, sd, sd / math.sqrt(NCHAINS)))
    f.close()
    return rows


if __name__ == "__main__":
    main()
