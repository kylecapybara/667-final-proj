#!/usr/bin/env python3
"""Compare near-terminal chain spans with the periodic flow-frame cell."""

from __future__ import annotations

import csv
import itertools
import math
import re
from collections import defaultdict, deque
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D


ROOT = Path(__file__).resolve().parents[1]
ANALYSIS = ROOT / "analysis"
RAW = ANALYSIS / "raw" / "runs"
SEEDS = ROOT / "seeds"
DT_FS = 20.0
RATE = {"low": 5.0e-7, "mid": 1.48817572082e-6, "high": 5.0e-6}
RATE_COLOR = {"low": "C0", "mid": "C1", "high": "C2"}
SIZE_MARKER = {128: "^", 512: "D"}
SIZE_COLOR = {128: "C0", 512: "C1"}


def read_topology(path: Path) -> dict[int, list[int]]:
    lines = path.read_text().splitlines()
    start = lines.index("Bonds") + 1
    graph: dict[int, list[int]] = defaultdict(list)
    for line in lines[start:]:
        fields = line.split()
        if not fields:
            if graph:
                break
            continue
        if len(fields) != 4 or not all(field.lstrip("+-").isdigit() for field in fields):
            break
        _, _, first, second = map(int, fields)
        graph[first].append(second)
        graph[second].append(first)
    return graph


def replicate_graph(graph: dict[int, list[int]], copies: int) -> dict[int, list[int]]:
    atom_count = max(graph)
    result: dict[int, list[int]] = defaultdict(list)
    for copy in range(copies):
        offset = copy * atom_count
        for atom, neighbors in graph.items():
            result[atom + offset].extend(neighbor + offset for neighbor in neighbors)
    return result


def read_cfg(path: Path):
    lines = path.read_text().splitlines()
    particle_count = int(lines[0].split("=")[1])
    h = [[0.0] * 3 for _ in range(3)]
    for line in lines[2:11]:
        match = re.match(r"H0\((\d),(\d)\)\s*=\s*([-+0-9.eE]+)", line)
        if match:
            row, col, value = match.groups()
            h[int(row) - 1][int(col) - 1] = float(value)
    scale = float(lines[1].split("=")[1].split()[0])
    h = [[value * scale for value in row] for row in h]
    entry_index = next(index for index, line in enumerate(lines) if line.startswith("entry_count"))
    index = entry_index + 1
    while index < len(lines) and lines[index].startswith("auxiliary["):
        index += 1
    while index < len(lines) and not lines[index].strip():
        index += 1
    atoms = {}
    for _ in range(particle_count):
        values = lines[index + 2].split()
        frac = tuple(float(value) for value in values[:3])
        atom_id, molecule_id = map(int, values[3:5])
        atoms[atom_id] = {"mol": molecule_id, "frac": frac}
        index += 3
    if len(atoms) != particle_count:
        raise ValueError(f"Read {len(atoms)} of {particle_count} atoms from {path}")
    return h, atoms


def row_vector(frac, h):
    return tuple(sum(frac[j] * h[j][i] for j in range(3)) for i in range(3))


def sub(a, b):
    return tuple(a[i] - b[i] for i in range(3))


def add(a, b):
    return tuple(a[i] + b[i] for i in range(3))


def norm(v):
    return math.sqrt(sum(value * value for value in v))


def nearest_bond_displacement(first, second, h):
    delta = sub(second, first)
    best = None
    for image in itertools.product(range(-2, 3), repeat=3):
        candidate = row_vector(tuple(delta[i] - image[i] for i in range(3)), h)
        length = norm(candidate)
        if best is None or length < best[0]:
            best = (length, candidate)
    return best[1]


def shortest_lattice_vector(h):
    candidates = []
    for coeffs in itertools.product(range(-4, 5), repeat=3):
        if coeffs == (0, 0, 0):
            continue
        vector = row_vector(coeffs, h)
        candidates.append((norm(vector), coeffs, vector))
    candidates.sort(key=lambda item: item[0])
    if any(abs(value) == 4 for value in candidates[0][1]):
        raise ValueError("Shortest lattice vector reached search boundary")
    return candidates[0]


def analyze_frame(path: Path, graph: dict[int, list[int]]):
    h, atoms = read_cfg(path)
    cell_length, cell_coeffs, cell_vector = shortest_lattice_vector(h)
    unit = tuple(value / cell_length for value in cell_vector)
    by_molecule: dict[int, list[int]] = defaultdict(list)
    for atom_id, atom in atoms.items():
        by_molecule[atom["mol"]].append(atom_id)
    frac = np.zeros((max(atoms) + 1, 3), dtype=float)
    for atom_id, atom in atoms.items():
        frac[atom_id] = atom["frac"]
    bond_pairs = [(atom, neighbor) for atom, neighbors in graph.items() for neighbor in neighbors if atom < neighbor]
    pair_array = np.asarray(bond_pairs, dtype=np.int64)
    deltas = frac[pair_array[:, 1]] - frac[pair_array[:, 0]]
    offsets = np.asarray(list(itertools.product(range(-2, 3), repeat=3)), dtype=float)
    bond_displacement = {}
    for start in range(0, len(pair_array), 8192):
        stop = min(start + 8192, len(pair_array))
        candidates = deltas[start:stop, None, :] - offsets[None, :, :]
        cartesian = candidates @ np.asarray(h)
        length2 = np.einsum("bki,bki->bk", cartesian, cartesian)
        chosen = np.argmin(length2, axis=1)
        vectors = cartesian[np.arange(stop - start), chosen]
        for (first, second), vector in zip(pair_array[start:stop], vectors):
            v = tuple(float(x) for x in vector)
            bond_displacement[(int(first), int(second))] = v
            bond_displacement[(int(second), int(first))] = tuple(-x for x in v)
    rgs, spans, bond_lengths = [], [], []
    rgs_by_molecule = {}
    for molecule, ids in by_molecule.items():
        allowed = set(ids)
        if any(neighbor not in allowed for atom_id in ids for neighbor in graph[atom_id]):
            raise ValueError(f"Topology crosses molecule boundary at molecule {molecule} in {path.name}")
        root = min(ids)
        positions = {root: row_vector(atoms[root]["frac"], h)}
        queue = deque([root])
        while queue:
            parent = queue.popleft()
            for child in graph[parent]:
                if child in positions:
                    continue
                delta = bond_displacement[(parent, child)]
                bond_lengths.append(norm(delta))
                positions[child] = add(positions[parent], delta)
                queue.append(child)
        if len(positions) != len(ids):
            raise ValueError(f"Disconnected chain {molecule} in {path.name}")
        coords = list(positions.values())
        center = tuple(sum(point[axis] for point in coords) / len(coords) for axis in range(3))
        rg = math.sqrt(sum(sum((point[axis] - center[axis]) ** 2 for axis in range(3)) for point in coords) / len(coords))
        projected = [sum(point[axis] * unit[axis] for axis in range(3)) for point in coords]
        rgs.append(rg)
        rgs_by_molecule[molecule] = rg
        spans.append(max(projected) - min(projected))
    rgs.sort()
    spans.sort()
    match = re.search(r"flow\.(\d+)\.cfg$", path.name)
    metrics = {
        "snapshot": path.name, "step": int(match.group(1)), "chain_count": len(by_molecule),
        "shortest_lattice_vector_A": cell_length, "shortest_lattice_coeffs": " ".join(map(str, cell_coeffs)),
        "mean_Rg_A": float(np.mean(rgs)), "median_Rg_A": rgs[len(rgs) // 2],
        "p95_Rg_A": rgs[int(0.95 * (len(rgs) - 1))], "max_Rg_A": max(rgs),
        "mean_bond_length_A": float(np.mean(bond_lengths)), "max_bond_length_A": max(bond_lengths),
        "median_span_A": spans[len(spans) // 2],
        "median_span_over_shortest_vector": spans[len(spans) // 2] / cell_length,
        "fraction_chains_span_over_shortest_vector": sum(span > cell_length for span in spans) / len(spans),
        "max_span_over_shortest_vector": max(spans) / cell_length,
    }
    return metrics, rgs_by_molecule


def save_figure(fig, stem: str):
    out = ANALYSIS / "figures"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{stem}.png", dpi=220, bbox_inches="tight", facecolor="white")
    fig.savefig(out / f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_structure(rows: list[dict[str, object]]):
    rows = [row for row in rows if row["phase"] == "latest_saved"]
    conditions = [(128, "low"), (128, "mid"), (512, "mid"), (128, "high"), (512, "high")]
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.4))
    metrics = [("fraction_chains_span_over_shortest_vector", "Fraction of chains longer than the shortest cell repeat"),
               ("median_span_over_shortest_vector", "Median chain span / shortest cell repeat")]
    x = np.arange(len(conditions))
    for ax, (key, ylabel) in zip(axes, metrics):
        for index, (chains, rate) in enumerate(conditions):
            selected = [r for r in rows if r["chains"] == chains and r["rate_label"] == rate]
            values = np.array([float(r[key]) for r in selected])
            if not len(values):
                continue
            jitter = np.linspace(-0.06, 0.06, len(values)) if len(values) > 1 else np.array([0.0])
            color = RATE_COLOR[rate]
            ax.scatter(index + jitter, values, color=color, marker=SIZE_MARKER[chains], s=36,
                       edgecolors="black", linewidths=0.7, zorder=3)
            ax.errorbar(index, values.mean(), yerr=values.std(ddof=1) if len(values) > 1 else 0,
                        color=color, marker=SIZE_MARKER[chains], markersize=7, markeredgecolor="black",
                        markeredgewidth=0.8, capsize=3, linewidth=1.1, zorder=4)
        if key == "median_span_over_shortest_vector":
            ax.axhline(1.0, color="black", linestyle="--", linewidth=1.0, label="one cell repeat")
        ax.set_xticks(x, [f"N={n}\n{rate}" for n, rate in conditions])
        ax.set_ylabel(ylabel)
        ax.grid(True, axis="y", alpha=0.2, zorder=0)
        if key == "median_span_over_shortest_vector":
            ax.legend(frameon=True, loc="best", fontsize=8)
    save_figure(fig, "latest_saved_chain_span")


def main():
    graph128 = read_topology(SEEDS / "size128_b02_a08.data")
    graph64 = read_topology(SEEDS / "size064_b02_a08.data")
    graph512 = replicate_graph(graph64, 8)
    rows = []
    start_profiles = defaultdict(dict)
    for case_dir in sorted(path for path in RAW.iterdir() if path.is_dir() and "_rep" in path.name):
        parts = case_dir.name.split("_")
        chains = int(parts[0][1:])
        rate_label = parts[1]
        graph = graph128 if chains == 128 else graph512
        snapshots = sorted(case_dir.glob("flow.*.cfg"), key=lambda p: int(re.search(r"flow\.(\d+)", p.name).group(1)))
        if not snapshots:
            continue
        for phase, path in (("flow_start", snapshots[0]), ("latest_saved", snapshots[-1])):
            result, profile = analyze_frame(path, graph)
            result.update({
                "case_id": case_dir.name, "chains": chains, "rate_label": rate_label,
                "phase": phase, "axial_rate_fs-1": RATE[rate_label],
                "hencky_strain": RATE[rate_label] * DT_FS * result["step"],
            })
            rows.append(result)
            if phase == "flow_start":
                start_profiles[case_dir.name] = profile
    out_csv = ANALYSIS / "structure_summary.csv"
    with out_csv.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    pair_rows = []
    grouped_profiles = defaultdict(list)
    for case_id, profile in start_profiles.items():
        pieces = case_id.split("_")
        grouped_profiles[f"{pieces[0]}_{pieces[1]}"].append((case_id, profile))
    group_corr_rows = []
    for group, members in grouped_profiles.items():
        correlations, differences = [], []
        for i in range(len(members)):
            for j in range(i + 1, len(members)):
                case_a, profile_a = members[i]
                case_b, profile_b = members[j]
                keys = sorted(set(profile_a).intersection(profile_b))
                a = np.array([profile_a[k] for k in keys])
                b = np.array([profile_b[k] for k in keys])
                corr = float(np.corrcoef(a, b)[0, 1]) if len(keys) > 2 else math.nan
                diff = float(np.mean(np.abs(a - b))) if len(keys) else math.nan
                correlations.append(corr)
                differences.append(diff)
                pair_rows.append({"group": group, "case_a": case_a, "case_b": case_b,
                                  "matched_chains": len(keys), "pearson_r_chain_Rg": corr,
                                  "mean_absolute_chain_Rg_difference_A": diff})
        group_corr_rows.append({"group": group, "n_replicas": len(members),
                                "mean_pairwise_pearson_r": float(np.nanmean(correlations)) if correlations else math.nan,
                                "min_pairwise_pearson_r": float(np.nanmin(correlations)) if correlations else math.nan,
                                "max_pairwise_pearson_r": float(np.nanmax(correlations)) if correlations else math.nan,
                                "mean_pairwise_absolute_Rg_difference_A": float(np.nanmean(differences)) if differences else math.nan})
    for name, data in (("replica_rg_profile_correlations.csv", pair_rows),
                       ("replica_rg_profile_group_summary.csv", group_corr_rows)):
        with (ANALYSIS / name).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    plt.rcParams.update({"font.size": 8.5, "axes.labelsize": 9.5, "legend.fontsize": 8,
                         "xtick.labelsize": 8, "ytick.labelsize": 8})
    plot_structure(rows)
    print(f"Analyzed {len(rows)//2} start/end frame pairs; wrote {out_csv} and replica Rg-profile correlations")


if __name__ == "__main__":
    main()
