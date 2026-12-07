#!/usr/bin/env python3
"""Backbone end-to-end relaxation time and Weissenberg number from LAMMPS dumps.

Reads one or more `dump custom` files with columns `id mol type x y z ix iy iz`
(e.g. the reequil.*.lammpstrj snapshots written during re-equilibration),
unwraps coordinates, and computes the backbone end-to-end vector R for every
chain. The normalized autocorrelation

    C(t) = < R(t0 + t) . R(t0) > / < R . R >

is averaged over chains and over every pair of time origins. A single
exponential C(t) = exp(-t / tau) is fitted through C(0) = 1 using lags where
C(t) > --cmin, and Wi = rate * tau is reported.

Backbone ends: beads are numbered backbone-first within each molecule, and
type 2 marks end beads, so the two lowest-ID type-2 beads in a molecule are the
backbone ends. This holds for the linear controls and the Aim 1/Aim 2 combs.

Usage:
    python relaxation_time.py run_dir/reequil.*.lammpstrj [--dt-fs 10]
        [--rate 1.488e9] [--csv out.csv] [--plot out]
"""
from __future__ import annotations

import argparse
import csv
import itertools
from pathlib import Path

import numpy as np


def read_frames(path: Path):
    """Yield (timestep, box_lengths, atoms array) for each frame in a dump."""
    with path.open() as f:
        while True:
            line = f.readline()
            if not line:
                return
            if not line.startswith("ITEM: TIMESTEP"):
                continue
            step = int(f.readline())
            f.readline()
            natoms = int(f.readline())
            f.readline()
            lengths = []
            for _ in range(3):
                lo, hi = map(float, f.readline().split()[:2])
                lengths.append(hi - lo)
            cols = f.readline().split()[2:]
            data = np.loadtxt(f, max_rows=natoms)
            yield step, np.array(lengths), cols, data


def backbone_vectors(cols, data, lengths):
    """Return (mol ids, R vectors) for every molecule, sorted by mol id."""
    c = {name: i for i, name in enumerate(cols)}
    for need in ("id", "mol", "type", "x", "y", "z", "ix", "iy", "iz"):
        if need not in c:
            raise SystemExit(f"dump is missing column '{need}'")
    order = np.lexsort((data[:, c["id"]], data[:, c["mol"]]))
    data = data[order]
    pos = data[:, [c["x"], c["y"], c["z"]]] + data[:, [c["ix"], c["iy"], c["iz"]]] * lengths
    mols = data[:, c["mol"]].astype(int)
    ends = data[:, c["type"]].astype(int) == 2
    mol_ids, R = [], []
    for m in np.unique(mols):
        idx = np.flatnonzero((mols == m) & ends)
        if len(idx) < 2:
            raise SystemExit(f"molecule {m} has fewer than two type-2 end beads")
        mol_ids.append(m)
        R.append(pos[idx[1]] - pos[idx[0]])
    return np.array(mol_ids), np.array(R)


def autocorrelation(times, vecs):
    """C(lag) averaged over chains and all origin pairs; returns sorted lags."""
    norm = np.mean(np.einsum("fci,fci->fc", vecs, vecs))
    acc = {}
    for i, j in itertools.combinations_with_replacement(range(len(times)), 2):
        lag = round(times[j] - times[i], 6)
        dots = np.einsum("ci,ci->c", vecs[i], vecs[j])
        acc.setdefault(lag, []).append(dots)
    lags = np.array(sorted(acc))
    C = np.array([np.mean(np.concatenate(acc[l])) / norm for l in lags])
    # chain-level standard error at each lag
    sem = np.array([np.std(np.concatenate(acc[l]), ddof=1) / norm
                    / np.sqrt(len(np.concatenate(acc[l]))) for l in lags])
    counts = np.array([len(acc[l]) for l in lags])
    return lags, C, sem, counts


def fit_tau(lags, C, cmin):
    """Least-squares fit of ln C = -t / tau through the origin."""
    use = (lags > 0) & (C > cmin)
    if not use.any():
        return float("nan"), 0
    t, y = lags[use], np.log(C[use])
    slope = np.sum(t * y) / np.sum(t * t)
    return -1.0 / slope, int(use.sum())


def save_plot(lags, C, sem, tau, stem):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(4.5, 3.5))
    ax.errorbar(lags, C, yerr=sem, fmt="o", mec="k", capsize=3, label="simulation")
    if np.isfinite(tau):
        tt = np.linspace(0, lags.max(), 200)
        ax.plot(tt, np.exp(-tt / tau), "-", label="exponential fit")
    ax.set_xlabel(r"$t$ (ns)")
    ax.set_ylabel(r"$\langle \mathbf{R}(t)\cdot\mathbf{R}(0)\rangle / \langle R^2\rangle$")
    ax.set_ylim(bottom=min(0, C.min() - 0.05))
    ax.legend(loc="upper right", frameon=True)
    for ext in ("png", "pdf"):
        fig.savefig(f"{stem}.{ext}", dpi=600, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dumps", nargs="+", type=Path)
    ap.add_argument("--dt-fs", type=float, default=10.0,
                    help="MD timestep in fs used when the dump was written (default 10)")
    ap.add_argument("--rate", type=float, default=1.48817572082e9,
                    help="axial extension rate in 1/s (default 1.488e9)")
    ap.add_argument("--cmin", type=float, default=0.05,
                    help="ignore lags with C below this in the fit (default 0.05)")
    ap.add_argument("--csv", type=Path, help="write C(t) table here")
    ap.add_argument("--plot", help="file stem for C(t) figure (.png and .pdf)")
    args = ap.parse_args()

    frames = {}
    mol_ref = None
    for path in args.dumps:
        for step, lengths, cols, data in read_frames(path):
            mols, R = backbone_vectors(cols, data, lengths)
            if mol_ref is None:
                mol_ref = mols
            elif not np.array_equal(mols, mol_ref):
                raise SystemExit(f"{path}: molecule set differs from first frame")
            frames[step] = R
    if len(frames) < 2:
        raise SystemExit("need at least two frames")

    steps = sorted(frames)
    times = np.array([(s - steps[0]) * args.dt_fs * 1e-6 for s in steps])  # ns
    vecs = np.stack([frames[s] for s in steps])
    lags, C, sem, counts = autocorrelation(times, vecs)
    tau, nfit = fit_tau(lags, C, args.cmin)

    r2 = np.mean(np.einsum("fci,fci->fc", vecs, vecs))
    print(f"frames: {len(steps)}  chains: {vecs.shape[1]}  span: {times[-1]:.3f} ns")
    print(f"<R^2>^(1/2) backbone: {np.sqrt(r2):.1f} A")
    print(f"{'lag (ns)':>10} {'C(t)':>8} {'SEM':>7} {'origins':>8}")
    for l, c, s, n in zip(lags, C, sem, counts):
        print(f"{l:10.3f} {c:8.4f} {s:7.4f} {n:8d}")
    if np.isfinite(tau):
        print(f"tau = {tau:.2f} ns (fit over {nfit} nonzero lags with C > {args.cmin})")
        print(f"Wi = rate * tau = {args.rate * tau * 1e-9:.1f}")
        if times[-1] < tau:
            print("warning: trajectory is shorter than tau; the fit is an extrapolation")
    else:
        print("no lags above cmin; C(t) decayed before the first nonzero lag")

    if args.csv:
        with args.csv.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["lag_ns", "C", "sem", "origin_pairs"])
            w.writerows(zip(lags, C, sem, counts))
    if args.plot:
        save_plot(lags, C, sem, tau, args.plot)


if __name__ == "__main__":
    main()
