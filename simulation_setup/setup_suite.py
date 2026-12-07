#!/usr/bin/env python3
"""Generate the reviewed UEF validation and plateau-candidate inputs."""

from pathlib import Path
import csv
import hashlib
import re
import shutil
from decimal import Decimal


ROOT = Path(__file__).resolve().parent
DT_FS = 20.0
BASELINE_STEPS = 2000
TABLE_N_RE = re.compile(rb"(?m)^(N[ \t]+)([0-9]+(?:\.[0-9]+)?)(?=[ \t\r\n])")

ARCH_SOURCE = "$HOME/cg4_architecture_matrix_8_20261027/final project/runs"
SIZE_SOURCE = "$HOME/cg4_size_sweep_20261029/final_project/runs"

RESTARTS = {
    "arch_b01_a08.restart": (f"{ARCH_SOURCE}/cg4_arch_b01_a08/relaxed_final.restart", "624f023cc0d18fb58be21b442b0e4c738c93330a79806c0e63506e251fc54010"),
    "arch_b01_a24.restart": (f"{ARCH_SOURCE}/cg4_arch_b01_a24/relaxed_final.restart", "567a872f237fa95d44f120363490998bddcfd8d0a6f7764944b8cce128ee548f"),
    "arch_b02_a08.restart": (f"{ARCH_SOURCE}/cg4_arch_b02_a08/relaxed_final.restart", "963b6256df6198745f2714f55bdb203f2f94a6cb59165878d76ff85ecb307f5a"),
    "arch_b02_a24.restart": (f"{ARCH_SOURCE}/cg4_arch_b02_a24/relaxed_final.restart", "40cf3a35867f8e94c4a0c779f756260a20ef5d68fa426faa67d67127b48fb693"),
    "arch_b03_a08.restart": (f"{ARCH_SOURCE}/cg4_arch_b03_a08/relaxed_final.restart", "381677c3a81063a9184678f13e460560be1aed7542b32a6531283478dadef7cb"),
    "arch_b03_a24.restart": (f"{ARCH_SOURCE}/cg4_arch_b03_a24/relaxed_final.restart", "32a1483c4d0fde566d127f5c26ab95599dcf6263880efc1c910675593bd3e9cb"),
    "arch_b04_a08.restart": (f"{ARCH_SOURCE}/cg4_arch_b04_a08/relaxed_final.restart", "3c6e80c2df291a2fa8b45afbaf6a051165b6fc3e48be4d6f4897a0df4b78f757"),
    "arch_b04_a24.restart": (f"{ARCH_SOURCE}/cg4_arch_b04_a24/relaxed_final.restart", "8e8cd67d48f8db6f94279b108e98aba82a91e92f954c24fb7d5a9b27bc490b59"),
    "size064_b02_a08.restart": (f"{SIZE_SOURCE}/cg4_size064_b02_a08/relaxed_final.restart", "7f6dd52b0876ed93ef92e78189b9f8eb0af02375a1622c449d1632d86c82090b"),
    "size096_b02_a08.restart": (f"{SIZE_SOURCE}/cg4_size096_b02_a08/relaxed_final.restart", "57cd95521c5f17f9563fc33558045931f0254796388f418727d9b93a33f23579"),
    "size128_b02_a08.restart": (f"{SIZE_SOURCE}/cg4_size128_b02_a08/relaxed_final.restart", "f2728e5b6eaef69cf99c16528355dc155f7e869f3e11a5f1b4a69b4777abc317"),
}

CASES = []

# Same-binary method control against UEF for the sparse-short B02/A08 start.
CASES.append({
    "case_id": "sllod_b02_a08_r5e-6_e1p5",
    "method": "SLLOD-control",
    "seed": "arch_b02_a08.restart",
    "rate_fs-1": 5.0e-6,
    "target_strain": 1.5,
    "role": "method-control",
    "candidate_for_steady_state": "no",
})

# Eight architecture checks, 32 chains each, at the high rate to strain 1.5.
for branches, arm in [(b, a) for b in range(1, 5) for a in (8, 24)]:
    name = f"arch_b{branches:02d}_a{arm:02d}"
    CASES.append({
        "case_id": f"{name}_uef_r5e-6_e1p5",
        "method": "UEF",
        "seed": f"{name}.restart",
        "rate_fs-1": 5.0e-6,
        "target_strain": 1.5,
        "role": "architecture-diagnostic",
        "candidate_for_steady_state": "no",
    })

# Size/rate corners. The four strain-5 jobs are the plateau candidates.
for nchain in (64, 96, 128):
    seed = f"size{nchain:03d}_b02_a08.restart"
    for rate_tag, rate in (("low5e-7", 5.0e-7), ("mid1p488e-6", 1.48817572082e-6), ("high5e-6", 5.0e-6)):
        long_candidate = rate_tag == "mid1p488e-6" or (nchain == 128 and rate_tag == "high5e-6")
        target = 5.0 if long_candidate else 3.0
        CASES.append({
            "case_id": f"size{nchain:03d}_{rate_tag}_e{int(target)}",
            "method": "UEF",
            "seed": seed,
            "rate_fs-1": rate,
            "target_strain": target,
            "role": "steady-state-candidate" if long_candidate else "rate-size-diagnostic",
            "candidate_for_steady_state": "yes" if long_candidate else "no",
        })


def fmt(value):
    return f"{value:.12g}"


def input_forcefield(seed):
    data_seed = seed.replace(".restart", ".data")
    return f"""units          real
atom_style     molecular
boundary       p p p
read_data      ../../seeds/{data_seed} nocoeff

# Binary restarts preserve this nonbonded topology rule; text data files do not.
special_bonds  lj 0.0 1.0 1.0 angle yes dihedral yes

# Restore the supplied, unchanged CG4 force-field tables from the restart.
pair_style     table spline 1000
pair_coeff     1 1 ../../potentials/CG_CG.pot_new Nonbonded_AA 11.925
pair_coeff     1 2 ../../potentials/CG_CG.pot_new Nonbonded_AA 11.925
pair_coeff     2 2 ../../potentials/CG_CG.pot_new Nonbonded_AA 11.925
bond_style     table spline 2500
bond_coeff     1 ../../potentials/pe4_bond_opls.txt Bonded_b1
angle_style    table spline 9000
angle_coeff    1 ../../potentials/pe4_angle_opls.txt Angle_ang

neighbor       2.0 bin
neigh_modify   every 1 delay 0 check yes
comm_modify    vel yes
timestep       {DT_FS}
thermo         100

# A short 500 K pre-flow baseline supplies the finite-sample stress offset.
compute        Tbase all temp
compute        Pbase all pressure Tbase
thermo_style   custom step c_Tbase c_Pbase[1] c_Pbase[2] c_Pbase[3] density lx ly lz
thermo_modify  flush yes
fix            base all nvt temp 500.0 500.0 20000.0
fix            baseout all ave/time 10 1 10 c_Tbase c_Pbase[1] c_Pbase[2] c_Pbase[3] c_Pbase[4] c_Pbase[5] c_Pbase[6] file baseline_stress.dat
run            {BASELINE_STEPS}
unfix          baseout
unfix          base
uncompute      Pbase
uncompute      Tbase
reset_timestep 0
"""


def uef_input(case, nsteps, dump_every=5000):
    rate = case["rate_fs-1"]
    half_rate = -0.5 * rate
    return input_forcefield(case["seed"]) + f"""
# UEF strain is along z: exx=eyy=-edot/2 and ezz=+edot.
# Starting restarts are orthogonal and cubic; UEF requires a triclinic box.
change_box     all triclinic
fix            flow all nvt/uef temp 500.0 500.0 20000.0 erate {fmt(half_rate)} {fmt(half_rate)}
fix            mom all momentum 100 linear 1 1 1
thermo_style   custom step c_flow_temp c_flow_press[1] c_flow_press[2] c_flow_press[3] c_flow_press[4] c_flow_press[5] c_flow_press[6] density lx ly lz xy xz yz
thermo_modify  flush yes
fix            flowout all ave/time 10 1 10 c_flow_temp c_flow_press[1] c_flow_press[2] c_flow_press[3] c_flow_press[4] c_flow_press[5] c_flow_press[6] file flow_stress.dat
dump           cfg all cfg/uef {dump_every} flow.*.cfg mass type xs ys zs id mol
dump           shp all custom {dump_every} shape.*.lammpstrj id mol type xu yu zu ix iy iz
dump_modify    shp sort id
print          "UEF rate={fmt(rate)} fs^-1; target Hencky strain={fmt(case['target_strain'])}; steps={nsteps}"
run            {nsteps}
# Write while the UEF fix is active so the restart retains cumulative strain.
write_restart  uef_final.restart
undump         cfg
undump         shp
unfix          flowout
unfix          mom
unfix          flow
thermo_style   custom step temp press density lx ly lz
thermo_modify  flush yes
write_data     uef_final.data
"""


def sllod_input(case, nsteps):
    rate = case["rate_fs-1"]
    half_rate = -0.5 * rate
    return input_forcefield(case["seed"]) + f"""
# Same binary, same B02/A08 restart and same rate as the UEF architecture case.
fix            deform all deform 1 x trate {fmt(half_rate)} y trate {fmt(half_rate)} z trate {fmt(rate)} remap v units box
fix            flow all nvt/sllod temp 500.0 500.0 20000.0
fix            mom all momentum 100 linear 1 1 1
compute        Pflow all pressure flow_temp
thermo_style   custom step c_flow_temp c_Pflow[1] c_Pflow[2] c_Pflow[3] c_Pflow[4] c_Pflow[5] c_Pflow[6] density lx ly lz
thermo_modify  flush yes
fix            flowout all ave/time 10 1 10 c_flow_temp c_Pflow[1] c_Pflow[2] c_Pflow[3] c_Pflow[4] c_Pflow[5] c_Pflow[6] file flow_stress.dat
dump           shp all custom 5000 shape.*.lammpstrj id mol type xu yu zu ix iy iz
dump_modify    shp sort id
print          "SLLOD control rate={fmt(rate)} fs^-1; target Hencky strain={fmt(case['target_strain'])}; steps={nsteps}"
run            {nsteps}
write_restart  sllod_final.restart
undump         shp
unfix          flowout
unfix          mom
uncompute      Pflow
unfix          flow
unfix          deform
thermo_style   custom step temp press density lx ly lz
thermo_modify  flush yes
write_data     sllod_final.data
"""


def stage_potential(source, target):
    """Copy a table and normalize only integer-valued N header formatting."""
    original = source.read_bytes()

    def integer_count(match):
        value = Decimal(match.group(2).decode("ascii"))
        if value != value.to_integral_value():
            raise ValueError(f"Non-integer table point count in {source}: {value}")
        return match.group(1) + str(int(value)).encode("ascii")

    staged, count = TABLE_N_RE.subn(integer_count, original)
    if count != 1:
        raise ValueError(f"Expected one N header in {source}, found {count}")
    target.write_bytes(staged)
    shutil.copystat(source, target)
    source_hash = hashlib.sha256(original).hexdigest()
    staged_hash = hashlib.sha256(staged).hexdigest()
    change = "unchanged" if staged == original else "integer_format_for_N_header"
    return source_hash, staged_hash, change


def main():
    potentials_source = ROOT.parents[1] / "potentials"
    potentials_target = ROOT / "potentials"
    potentials_target.mkdir(exist_ok=True)
    potential_rows = []
    for filename in ("CG_CG.pot_new", "pe4_bond_opls.txt", "pe4_angle_opls.txt"):
        source_hash, staged_hash, change = stage_potential(
            potentials_source / filename,
            potentials_target / filename,
        )
        potential_rows.append((filename, source_hash, staged_hash, change))

    with (ROOT / "potential_manifest.tsv").open("w") as stream:
        stream.write("filename\tsource_sha256\tstaged_sha256\tstaging_change\n")
        for row in potential_rows:
            stream.write("\t".join(row) + "\n")

    (ROOT / "seeds").mkdir(exist_ok=True)
    with (ROOT / "seed_manifest.tsv").open("w") as stream:
        stream.write("staged_name\tremote_source\tsha256\n")
        for name, (source, digest) in RESTARTS.items():
            stream.write(f"{name}\t{source}\t{digest}\n")
    with (ROOT / "seeds.sha256").open("w") as stream:
        for name, (_, digest) in RESTARTS.items():
            stream.write(f"{digest}  {name}\n")

    rows = []
    for case in CASES:
        case_dir = ROOT / "runs" / case["case_id"]
        case_dir.mkdir(parents=True, exist_ok=True)
        nsteps = int(round(case["target_strain"] / (case["rate_fs-1"] * DT_FS)))
        input_name = "in.sllod" if case["method"] == "SLLOD-control" else "in.uef"
        contents = sllod_input(case, nsteps) if input_name == "in.sllod" else uef_input(case, nsteps)
        (case_dir / input_name).write_text(contents)
        rows.append((case["case_id"], input_name))
        case["nsteps"] = nsteps

    preflight = {
        "case_id": "preflight_size128_high_e0p1",
        "method": "UEF-preflight",
        "seed": "size128_b02_a08.restart",
        "rate_fs-1": 5.0e-6,
        "target_strain": 0.1,
    }
    preflight_dir = ROOT / "runs" / "preflight"
    preflight_dir.mkdir(parents=True, exist_ok=True)
    (preflight_dir / "in.preflight").write_text(uef_input(preflight, 2000, dump_every=500))

    with (ROOT / "job_map.tsv").open("w") as stream:
        for case_id, input_name in rows:
            stream.write(f"{case_id}\t{input_name}\n")
    fieldnames = ["case_id", "method", "seed", "rate_fs-1", "target_strain", "nsteps", "role", "candidate_for_steady_state"]
    with (ROOT / "case_table.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(CASES)
    print(f"Generated {len(CASES)} main cases and one 2,000-step UEF preflight in {ROOT}")


if __name__ == "__main__":
    main()
