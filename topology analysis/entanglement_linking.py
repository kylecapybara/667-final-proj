#!/usr/bin/env python3
"""Pairwise Gauss linking numbers between molecules in the final extensional frames.

For molecules i and j, Lk_ij = sum over all bond segments of i and all bond
segments of j of the Gauss segment-pair solid angle, divided by 4 pi. Molecule j
is shifted by one periodic lattice vector so its centroid is nearest molecule i
(one image per pair). Output: one row per run with pair statistics.
"""
import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analyze_topology as at  # noqa: E402
import linking as lk  # noqa: E402


def molecule_bonds(r, adj_idx, mol_arr):
    """Return dict molecule -> (P, Q) arrays of bond endpoints (unwrapped Cartesian)."""
    out = {}
    for m in np.unique(mol_arr):
        atoms = np.where(mol_arr == m)[0]
        P, Q = [], []
        for i in atoms:
            for j in adj_idx[i]:
                if j > i:
                    P.append(r[i])
                    Q.append(r[j])
        out[m] = (np.array(P), np.array(Q))
    return out


def pair_linking(bi, bj, shift):
    Pi, Qi = bi
    Pj, Qj = bj
    Pj = Pj + shift
    Qj = Qj + shift
    a1, a2 = Pi[:, None, :], Qi[:, None, :]
    b1, b2 = Pj[None, :, :], Qj[None, :, :]
    P1 = a1 - b1
    P2 = a2 - b1
    P3 = a2 - b2
    P4 = a1 - b2
    omega = lk.tri_solid_angle(P1, P2, P3) + lk.tri_solid_angle(P1, P3, P4)
    return omega.sum() / (4.0 * np.pi)


def run_stats(run_dir, cfg_rel):
    mol, adj = at.read_start(run_dir / "start.data")
    H, arr = at.read_cfg(run_dir.parent / cfg_rel)
    ids = arr[:, 3].astype(int)
    order = np.argsort(ids)
    s = arr[order, :3]
    ids = ids[order]
    idx = {int(i): k for k, i in enumerate(ids)}
    adj_idx = {idx[a]: {idx[b] for b in nb} for a, nb in adj.items()}
    cfg_mol = dict(zip(arr[:, 3].astype(int), arr[:, 4].astype(int)))
    mol_arr = np.array([cfg_mol[int(i)] for i in ids])
    s_un = at.unwrap(s, adj_idx, None)
    r = at.to_cart(s_un, H)
    bonds = molecule_bonds(r, adj_idx, mol_arr)
    mols = sorted(bonds)
    centroids = {m: r[mol_arr == m].mean(0) for m in mols}
    Hm = H  # rows convention: r = s @ H
    Hinv = np.linalg.inv(Hm)
    vals = []
    for a in range(len(mols)):
        for b in range(a + 1, len(mols)):
            mi, mj = mols[a], mols[b]
            ds = (centroids[mj] - centroids[mi]) @ Hinv
            shift_vec = -np.round(ds) @ Hm
            vals.append(pair_linking(bonds[mi], bonds[mj], shift_vec))
    vals = np.array(vals)
    return dict(
        pairs=len(vals),
        mean_abs_Lk=float(np.abs(vals).mean()),
        mean_Lk=float(vals.mean()),
        frac_abs_Lk_gt_0p5=float((np.abs(vals) > 0.5).mean()),
        max_abs_Lk=float(np.abs(vals).max()),
    )


def main():
    manifest = [l.split() for l in (HERE / "data" / "manifest_remote.txt").read_text().splitlines()]
    rows = []
    for run, cfg_rel in manifest:
        stats = run_stats(HERE / "structures" / run, cfg_rel)
        st = dict(run=run, **stats)
        rows.append(st)
        print(run, round(st["mean_abs_Lk"], 3), round(st["frac_abs_Lk_gt_0p5"], 3), flush=True)
    out = HERE / "data" / "linking_summary.csv"
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("wrote", out)


if __name__ == "__main__":
    main()
