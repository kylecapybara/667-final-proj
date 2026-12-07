#!/usr/bin/env python3
"""Topology of final structures for the 51-run extensional collection.

For each run:
  * verify architecture from start.data (bonds): branch points, arm lengths
  * unwrap the final flow frame (cfg, scaled coordinates) by walking bonds
  * chain size (Rg), end-to-end distance, and inter-chain bead contacts
Writes per-run and summary CSVs to data/.
"""
import csv
import sys
from collections import defaultdict, deque
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
STRUCT = HERE / "structures"
CONTACT_CUTOFF = 6.0  # Angstrom, inter-chain bead-bead contact
H_CONVENTION = sys.argv[1] if len(sys.argv) > 1 else "rows"


def read_start(path):
    """Return molecule id per atom (id-indexed) and bond adjacency."""
    mol = {}
    adj = defaultdict(set)
    section = None
    with open(path) as fh:
        for line in fh:
            s = line.split()
            if not s:
                continue
            if s[0] in ("Atoms", "Bonds", "Velocities", "Masses", "Angles"):
                section = s[0]
                continue
            if section == "Atoms" and len(s) >= 2 and s[0].isdigit():
                mol[int(s[0])] = int(s[1])
            elif section == "Bonds" and len(s) == 4 and s[0].isdigit():
                a, b = int(s[2]), int(s[3])
                adj[a].add(b)
                adj[b].add(a)
    return mol, adj


def architecture(adj, mol):
    """Branch points (deg 3), ends (deg 1), and arm bead counts per molecule."""
    out = {}
    for m in sorted(set(mol.values())):
        atoms = [i for i, mm in mol.items() if mm == m]
        deg = {i: len(adj[i]) for i in atoms}
        branch = [i for i in atoms if deg[i] == 3]
        ends = [i for i in atoms if deg[i] == 1]
        arm_lengths = []
        for b in branch:
            for nb in adj[b]:
                prev, cur, n = b, nb, 1
                while deg[cur] == 2:
                    nxt = next(x for x in adj[cur] if x != prev)
                    prev, cur, n = cur, nxt, n + 1
                if deg[cur] == 1:
                    arm_lengths.append(n)
        out[m] = dict(branch=len(branch), ends=len(ends), arm_lengths=sorted(arm_lengths), atoms=len(atoms))
    return out


def read_cfg(path):
    lines = open(path).read().splitlines()
    n = int(lines[0].split("=")[1])
    H = np.zeros((3, 3))
    # H0(i,j) lines follow the "A = ..." line; order is H0(1,1),(1,2),(1,3),(2,1)...
    k = 2
    for i in range(3):
        for j in range(3):
            H[i, j] = float(lines[k].split("=")[1].split()[0])
            k += 1
    body = lines[lines.index(".NO_VELOCITY.") + 1 :]
    # Each atom: mass line, type line, data line (scaled xyz, id, mol)
    data = [l.split() for l in body if l.strip() and not l.strip()[0].isalpha()]
    # data lines have 5 numeric fields: xs ys zs id mol
    rows = [d for d in data if len(d) == 5]
    arr = np.array([[float(x) for x in r[:3]] + [int(r[3]), int(r[4])] for r in rows])
    assert len(arr) == n, (len(arr), n)
    return H, arr


def to_cart(s, H):
    if H_CONVENTION == "rows":
        return s @ H
    return s @ H.T


def unwrap(s, adj, mol_ids):
    """Unwrap scaled coordinates by walking bonds within each molecule."""
    s_un = s.copy()
    seen = np.zeros(len(s), dtype=bool)
    for start in range(len(s)):
        if seen[start]:
            continue
        seen[start] = True
        q = deque([start])
        while q:
            i = q.popleft()
            for j in adj[i]:
                if not seen[j]:
                    ds = s[j] - s[i]
                    ds -= np.round(ds)
                    s_un[j] = s_un[i] + ds
                    seen[j] = True
                    q.append(j)
    return s_un


def inter_chain_contacts(r, mol, H):
    """Count inter-chain bead pairs within cutoff, periodic (fractional minimum image)."""
    Hinv = np.linalg.inv(H if H_CONVENTION == "rows" else H.T)
    s = r @ Hinv
    s = s - np.floor(s)
    count = 0
    for i in range(0, len(s), 512):
        ds = s[i : i + 512, None, :] - s[None, :, :]
        ds -= np.round(ds)
        cart = ds @ (H if H_CONVENTION == "rows" else H.T)
        d2 = (cart ** 2).sum(-1)
        same = mol[i : i + 512, None] == mol[None, :]
        count += int(((d2 < CONTACT_CUTOFF ** 2) & ~same).sum())
    return count / 2.0  # each pair counted twice


def main():
    manifest = [l.split() for l in (HERE / "data" / "manifest_remote.txt").read_text().splitlines()]
    rows_out = []
    for run, cfg_rel in manifest:
        start_path = STRUCT / run / "start.data"
        cfg_path = STRUCT / cfg_rel
        mol, adj = read_start(start_path)
        arch = architecture(adj, mol)
        H, arr = read_cfg(cfg_path)
        ids = arr[:, 3].astype(int)
        cfg_mol = dict(zip(ids, arr[:, 4].astype(int)))
        order = np.argsort(ids)
        s = arr[order, :3]
        ids_sorted = ids[order]
        # map LAMMPS ids -> row index
        idx = {int(i): k for k, i in enumerate(ids_sorted)}
        adj_idx = defaultdict(set)
        for a, nbs in adj.items():
            for b in nbs:
                adj_idx[idx[a]].add(idx[b])
        s_un = unwrap(s, adj_idx, None)
        r = to_cart(s_un, H)
        mol_arr = np.array([cfg_mol[int(i)] for i in ids_sorted])
        # per-molecule metrics
        rgs, ree_bb = [], []
        for m in np.unique(mol_arr):
            rm = r[mol_arr == m]
            cm = rm.mean(0)
            rgs.append(np.sqrt(((rm - cm) ** 2).sum(1).mean()))
        branch_counts = [v["branch"] for v in arch.values()]
        arm_all = sorted({x for v in arch.values() for x in v["arm_lengths"]})
        contacts = inter_chain_contacts(r, mol_arr, H)
        rows_out.append(
            dict(
                run=run,
                chains=len(arch),
                beads_per_chain=next(iter(arch.values()))["atoms"],
                branch_points_per_chain=float(np.mean(branch_counts)),
                ends_per_chain=float(np.mean([v["ends"] for v in arch.values()])),
                arm_lengths_seen=";".join(map(str, arm_all)),
                Rg_mean_A=float(np.mean(rgs)),
                Rg_SD_A=float(np.std(rgs, ddof=1)),
                interchain_contacts_per_chain=contacts / len(arch),
            )
        )
        print(run, rows_out[-1]["branch_points_per_chain"], round(rows_out[-1]["Rg_mean_A"], 2),
              round(rows_out[-1]["interchain_contacts_per_chain"], 1), flush=True)
    out = HERE / "data" / f"topology_summary_{H_CONVENTION}.csv"
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows_out[0]))
        w.writeheader()
        w.writerows(rows_out)
    print("wrote", out)


if __name__ == "__main__":
    main()
