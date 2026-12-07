#!/usr/bin/env python3
"""Build 32 sparse-short CG4 comb chains with table-derived local angles."""

from itertools import combinations
from pathlib import Path
import math
import random


SEED = 6676900
NCHAINS = 32
NBEADS = 192
NBACKBONE = 168
ARM_LENGTH = 8
BRANCH_POINTS = (41, 83, 125)
BOND_LENGTH = 4.40  # Angstrom
TEMPERATURE = 500.0  # K
RHO = 0.72  # g/cm^3
MASS_INTERIOR = 56.108  # g/mol; provisional pending source-data confirmation
MASS_TERMINAL = 57.116  # g/mol; provisional pending source-data confirmation
AVOGADRO = 6.02214076e23
KB_KCAL = 0.00198720425864083  # kcal/(mol K)


def read_angle_distribution(path):
    lines = path.read_text().splitlines()
    section = next(i for i, line in enumerate(lines) if line.strip() == "Angle_ang")
    rows = []
    for line in lines[section + 1:]:
        fields = line.split()
        if len(fields) != 4:
            if rows:
                break
            continue
        try:
            rows.append((float(fields[1]), float(fields[2])))
        except ValueError:
            continue
    if not rows:
        raise RuntimeError(f"No Angle_ang rows found in {path}")
    kbt = KB_KCAL * TEMPERATURE
    emin = min(energy for _, energy in rows)
    weights = [max(0.0, math.sin(math.radians(theta))) * math.exp(-(energy - emin) / kbt)
               for theta, energy in rows]
    total = sum(weights)
    cdf, running = [], 0.0
    for weight in weights:
        running += weight / total
        cdf.append(running)
    mean_cos_theta = sum(w * math.cos(math.radians(theta)) for (theta, _), w in zip(rows, weights)) / total
    mean_cos_turn = -mean_cos_theta
    c_inf = (1.0 + mean_cos_turn) / (1.0 - mean_cos_turn)
    return rows, cdf, mean_cos_theta, c_inf


def sample_angle(rng, distribution):
    rows, cdf, _, _ = distribution
    u = rng.random()
    lo, hi = 0, len(cdf) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if u <= cdf[mid]:
            hi = mid
        else:
            lo = mid + 1
    return rows[lo][0]


def unit_vector(rng):
    while True:
        v = [rng.gauss(0.0, 1.0) for _ in range(3)]
        norm = math.sqrt(sum(x * x for x in v))
        if norm > 1e-12:
            return [x / norm for x in v]


def next_direction(previous, theta_deg, rng):
    trial = unit_vector(rng)
    dot = sum(previous[d] * trial[d] for d in range(3))
    perpendicular = [trial[d] - dot * previous[d] for d in range(3)]
    norm = math.sqrt(sum(x * x for x in perpendicular))
    if norm < 1e-10:
        axis = min(range(3), key=lambda d: abs(previous[d]))
        perpendicular = [float(d == axis) - previous[d] * previous[axis] for d in range(3)]
        norm = math.sqrt(sum(x * x for x in perpendicular))
    perpendicular = [x / norm for x in perpendicular]
    turn = math.radians(180.0 - theta_deg)
    return [math.cos(turn) * previous[d] + math.sin(turn) * perpendicular[d] for d in range(3)]


def normalized(v):
    norm = math.sqrt(sum(x * x for x in v))
    if norm < 1e-10:
        raise RuntimeError("Degenerate branch-point bisector")
    return [x / norm for x in v]


def build_chain(rng, molecule_id, atom_start, box_length, distribution):
    coords = {}
    neighbors = {}
    bonds = []
    backbone = list(range(atom_start, atom_start + NBACKBONE))
    for atom_id in backbone:
        neighbors[atom_id] = []

    coords[backbone[0]] = [rng.uniform(-box_length / 2, box_length / 2) for _ in range(3)]
    backbone_dirs = {}
    for left, right in zip(backbone, backbone[1:]):
        if left == backbone[0]:
            direction = unit_vector(rng)
        else:
            direction = next_direction(backbone_dirs[left], sample_angle(rng, distribution), rng)
        backbone_dirs[right] = direction
        coords[right] = [coords[left][d] + BOND_LENGTH * direction[d] for d in range(3)]
        neighbors[left].append(right)
        neighbors[right].append(left)
        bonds.append((left, right))

    next_atom = atom_start + NBACKBONE
    for branch_index in BRANCH_POINTS:
        root = backbone[branch_index]
        left_neighbor = [-x for x in backbone_dirs[root]]
        right_neighbor = backbone_dirs[backbone[branch_index + 1]]
        direction = normalized([-(left_neighbor[d] + right_neighbor[d]) for d in range(3)])
        previous = root
        for arm_index in range(ARM_LENGTH):
            atom_id = next_atom
            next_atom += 1
            coords[atom_id] = [coords[previous][d] + BOND_LENGTH * direction[d] for d in range(3)]
            neighbors[atom_id] = []
            neighbors[previous].append(atom_id)
            neighbors[atom_id].append(previous)
            bonds.append((previous, atom_id))
            previous = atom_id
            if arm_index + 1 < ARM_LENGTH:
                direction = next_direction(direction, sample_angle(rng, distribution), rng)

    if next_atom - atom_start != NBEADS or len(bonds) != NBEADS - 1:
        raise RuntimeError("Generated chain size does not match requested topology")

    angles = []
    for center in sorted(neighbors):
        for a, c in combinations(sorted(neighbors[center]), 2):
            angles.append((a, center, c))
    atoms = []
    for atom_id in sorted(coords):
        atom_type = 2 if len(neighbors[atom_id]) == 1 else 1
        atoms.append((atom_id, molecule_id, atom_type, *coords[atom_id]))
    return atoms, bonds, angles


def main():
    rng = random.Random(SEED)
    terminal_count = NCHAINS * (2 + len(BRANCH_POINTS))
    interior_count = NCHAINS * NBEADS - terminal_count
    total_mass = interior_count * MASS_INTERIOR + terminal_count * MASS_TERMINAL
    box_length = ((total_mass * 1e24) / (RHO * AVOGADRO)) ** (1.0 / 3.0)
    distribution = read_angle_distribution(Path("../../potentials/pe4_angle_opls.txt"))

    atoms, bonds, angles = [], [], []
    atom_id = bond_id = angle_id = 1
    for molecule_id in range(1, NCHAINS + 1):
        chain_atoms, chain_bonds, chain_angles = build_chain(
            rng, molecule_id, atom_id, box_length, distribution)
        atoms.extend(chain_atoms)
        bonds.extend((bond_id + i, 1, *edge) for i, edge in enumerate(chain_bonds))
        angles.extend((angle_id + i, 1, *angle) for i, angle in enumerate(chain_angles))
        atom_id += len(chain_atoms)
        bond_id += len(chain_bonds)
        angle_id += len(chain_angles)

    if sum(atom[2] == 2 for atom in atoms) != terminal_count:
        raise RuntimeError("Terminal-bead count does not match tree topology")

    def wrap_and_image(x):
        image = math.floor((x + box_length / 2) / box_length)
        return x - image * box_length, image

    with Path("branched.data").open("w") as f:
        f.write("CG4 sparse-short comb melt; 32 chains; angle-table phantom-chain initializer\n\n")
        f.write(f"{len(atoms)} atoms\n{len(bonds)} bonds\n{len(angles)} angles\n")
        f.write("0 dihedrals\n0 impropers\n\n2 atom types\n1 bond types\n1 angle types\n")
        for axis in "xyz":
            f.write(f"{-box_length/2:.8f} {box_length/2:.8f} {axis}lo {axis}hi\n")
        f.write(f"\nMasses\n\n1 {MASS_INTERIOR:.6f}\n2 {MASS_TERMINAL:.6f}\n")
        f.write("\nAtoms # molecular\n\n")
        for atom, mol, typ, x, y, z in atoms:
            wrapped = [wrap_and_image(v) for v in (x, y, z)]
            xyz = [v[0] for v in wrapped]
            image = [v[1] for v in wrapped]
            f.write(f"{atom} {mol} {typ} {xyz[0]:.8f} {xyz[1]:.8f} {xyz[2]:.8f} "
                    f"{image[0]} {image[1]} {image[2]}\n")
        f.write("\nBonds\n\n")
        for row in bonds:
            f.write("{} {} {} {}\n".format(*row))
        f.write("\nAngles\n\n")
        for row in angles:
            f.write("{} {} {} {} {}\n".format(*row))

    _, _, mean_cos_theta, c_inf = distribution
    print(f"Wrote branched.data: {len(atoms)} atoms, {len(bonds)} bonds, {len(angles)} angles")
    print(f"Architecture: {NBACKBONE} backbone + {len(BRANCH_POINTS)} x {ARM_LENGTH}-bead arms per chain; {NCHAINS} chains")
    print(f"Seed {SEED}; density {RHO:.3f} g/cm^3; box {box_length:.4f} A; total molar mass {total_mass:.3f} g/mol")
    print(f"Angle-table Boltzmann initializer at {TEMPERATURE:.0f} K: mean cos(theta) {mean_cos_theta:.5f}, C_inf {c_inf:.4f}")
    print("Mass assignments are provisional until checked against original model data.")


if __name__ == "__main__":
    main()
