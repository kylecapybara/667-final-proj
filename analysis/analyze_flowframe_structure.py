#!/usr/bin/env python3
"""Unwrap chains in the UEF flow frame and compare them with the cell lattice."""

import csv
import itertools
import math
import re
from collections import defaultdict, deque
from pathlib import Path


ROOT = Path(__file__).resolve().parent
FLOW = ROOT / "flow_snapshots"
SEEDS = ROOT / "seeds_flow"
DT_FS = 20.0


def read_topology(path):
    bonds = []
    lines = path.read_text().splitlines()
    start = lines.index("Bonds") + 1
    for line in lines[start:]:
        fields = line.split()
        if not fields:
            if bonds:
                break
            continue
        if len(fields) != 4 or not all(field.lstrip("+-").isdigit() for field in fields):
            break
        _, _, first, second = map(int, fields)
        bonds.append((first, second))
    graph = defaultdict(list)
    for first, second in bonds:
        graph[first].append(second)
        graph[second].append(first)
    return graph


def read_cfg(path):
    lines = path.read_text().splitlines()
    particle_count = int(lines[0].split("=")[1])
    h = [[0.0] * 3 for _ in range(3)]
    for line in lines[2:11]:
        match = re.match(r"H0\((\d),(\d)\)\s*=\s*([-+0-9.eE]+)", line)
        if match:
            row, col, value = match.groups()
            h[int(row) - 1][int(col) - 1] = float(value)
    a_value = float(lines[1].split("=")[1].split()[0])
    h = [[value * a_value for value in row] for row in h]
    entry_index = next(index for index, line in enumerate(lines) if line.startswith("entry_count"))
    index = entry_index + 1
    while index < len(lines) and lines[index].startswith("auxiliary["):
        index += 1
    while index < len(lines) and not lines[index].strip():
        index += 1

    atoms = {}
    for _ in range(particle_count):
        if index + 2 >= len(lines):
            raise ValueError(f"Unexpected end of CFG file {path}")
        # Each AtomEye entry is mass, element, then scaled coordinates and auxiliaries.
        values = lines[index + 2].split()
        if len(values) < 5:
            raise ValueError(f"Malformed atom record in {path}: {lines[index + 2]}")
        frac = tuple(float(value) for value in values[:3])
        atom_id, molecule_id = map(int, values[3:5])
        atoms[atom_id] = {"mol": molecule_id, "frac": frac}
        index += 3
    if len(atoms) != particle_count:
        raise ValueError(f"Read {len(atoms)} of {particle_count} atoms in {path}")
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
        raise ValueError("Shortest lattice vector reached search boundary; widen enumeration")
    return candidates[0]


def unwrap_and_measure(atoms, graph, h):
    by_molecule = defaultdict(list)
    for atom_id, atom in atoms.items():
        by_molecule[atom["mol"]].append(atom_id)

    cell_length, cell_coeffs, cell_vector = shortest_lattice_vector(h)
    unit = tuple(value / cell_length for value in cell_vector)
    rgs = []
    projections = []
    bond_lengths = []
    for molecule, ids in by_molecule.items():
        allowed = set(ids)
        if any(neighbor not in allowed for atom_id in ids for neighbor in graph[atom_id]):
            raise ValueError(f"Bond crosses molecule boundary for molecule {molecule}")
        root = min(ids)
        positions = {root: row_vector(atoms[root]["frac"], h)}
        queue = deque([root])
        while queue:
            parent = queue.popleft()
            for child in graph[parent]:
                if child in positions:
                    continue
                delta = nearest_bond_displacement(atoms[parent]["frac"], atoms[child]["frac"], h)
                bond_lengths.append(norm(delta))
                positions[child] = add(positions[parent], delta)
                queue.append(child)
        if len(positions) != len(ids):
            raise ValueError(f"Molecule {molecule} is disconnected in the bond graph")
        coords = list(positions.values())
        center = tuple(sum(point[axis] for point in coords) / len(coords) for axis in range(3))
        rg = math.sqrt(sum(sum((point[axis] - center[axis]) ** 2 for axis in range(3)) for point in coords) / len(coords))
        along_shortest = [sum(point[axis] * unit[axis] for axis in range(3)) for point in coords]
        rgs.append(rg)
        projections.append(max(along_shortest) - min(along_shortest))

    return {
        "chain_count": len(by_molecule),
        "shortest_lattice_vector_A": cell_length,
        "shortest_lattice_coeffs": " ".join(map(str, cell_coeffs)),
        "mean_Rg_A": sum(rgs) / len(rgs),
        "median_Rg_A": sorted(rgs)[len(rgs) // 2],
        "p95_Rg_A": sorted(rgs)[int(0.95 * (len(rgs) - 1))],
        "max_Rg_A": max(rgs),
        "mean_bond_length_A": sum(bond_lengths) / len(bond_lengths),
        "max_bond_length_A": max(bond_lengths),
        "median_span_along_shortest_vector_A": sorted(projections)[len(projections) // 2],
        "fraction_chains_span_over_shortest_lattice_vector": sum(span > cell_length for span in projections) / len(projections),
        "max_span_over_shortest_lattice_vector": max(projections) / cell_length,
    }


def main():
    with (ROOT / "case_table.csv").open(newline="") as stream:
        cases = {row["case_id"]: row for row in csv.DictReader(stream)}
    rows = []
    for case_dir in sorted(path for path in FLOW.iterdir() if path.is_dir()):
        case_id = case_dir.name
        case = cases[case_id]
        rate = float(case["rate_fs-1"])
        seed_stem = case["seed"].removesuffix(".restart")
        topology = read_topology(SEEDS / f"{seed_stem}.data")
        for path in sorted(case_dir.glob("flow.*.cfg"), key=lambda item: int(re.search(r"flow\.(\d+)", item.name).group(1))):
            step = int(re.search(r"flow\.(\d+)", path.name).group(1))
            h, atoms = read_cfg(path)
            observed = unwrap_and_measure(atoms, topology, h)
            rows.append({
                "case_id": case_id,
                "snapshot": path.name,
                "step": step,
                "hencky_strain": f"{rate * DT_FS * step:.8g}",
                **{key: f"{value:.8g}" if isinstance(value, float) else value for key, value in observed.items()},
            })

    output = ROOT / "candidate_flowframe_structure_screen.csv"
    with output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {output} for {len(rows)} flow-frame snapshots")


if __name__ == "__main__":
    main()
