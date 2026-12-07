#!/usr/bin/env python3
"""Generate individual CG4 UEF re-equilibration, size, and plateau jobs."""

import csv
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / "cg4_uef_validation_suite_20261101"
DT = 20.0
EQ_STEPS = 1_325_213
BASELINE_STEPS = 2_000
DUMP_EVERY = 20_000
MID = 1.48817572082e-6
LOW = 5.0e-7
HIGH = 5.0e-6


def forcefield(data_path, replicate, seed):
    replicate_line = "replicate 2 2 2\n" if replicate else ""
    return f"""units          real
atom_style     molecular
boundary       p p p
read_data      {data_path} nocoeff
{replicate_line}special_bonds  lj 0.0 1.0 1.0 angle yes dihedral yes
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
timestep       {DT}
velocity       all create 500.0 {seed} mom yes rot yes dist gaussian
thermo         1000
compute        Teq all temp
compute        Peq all pressure Teq
thermo_style   custom step c_Teq c_Peq[1] c_Peq[2] c_Peq[3] density lx ly lz
thermo_modify  flush yes
fix            equil all nvt temp 500.0 500.0 20000.0
fix            eqout all ave/time 1000 1 1000 c_Teq c_Peq[1] c_Peq[2] c_Peq[3] file equilibration_stress.dat
print          "NVT re-equilibration: {EQ_STEPS} steps, {EQ_STEPS * DT / 1e6:.3f} ns; velocity seed {seed}"
run            {EQ_STEPS}
unfix          eqout
unfix          equil
uncompute      Peq
uncompute      Teq
reset_timestep 0
compute        Tbase all temp
compute        Pbase all pressure Tbase
thermo_style   custom step c_Tbase c_Pbase[1] c_Pbase[2] c_Pbase[3] density lx ly lz
fix            base all nvt temp 500.0 500.0 20000.0
fix            baseout all ave/time 10 1 10 c_Tbase c_Pbase[1] c_Pbase[2] c_Pbase[3] file baseline_stress.dat
run            {BASELINE_STEPS}
unfix          baseout
unfix          base
uncompute      Pbase
uncompute      Tbase
reset_timestep 0
"""


def uef_body(rate, strain):
    half = -0.5 * rate
    steps = int(round(strain / (rate * DT)))
    return f"""change_box     all triclinic
fix            flow all nvt/uef temp 500.0 500.0 20000.0 erate {half:.12g} {half:.12g}
fix            mom all momentum 100 linear 1 1 1
thermo_style   custom step c_flow_temp c_flow_press[1] c_flow_press[2] c_flow_press[3] density lx ly lz xy xz yz
thermo_modify  flush yes
fix            flowout all ave/time 10 1 10 c_flow_temp c_flow_press[1] c_flow_press[2] c_flow_press[3] c_flow_press[4] c_flow_press[5] c_flow_press[6] file flow_stress.dat
dump           cfg all cfg/uef {DUMP_EVERY} flow.*.cfg mass type xs ys zs id mol
dump           shp all custom {DUMP_EVERY} shape.*.lammpstrj id mol type xu yu zu ix iy iz
dump_modify    shp sort id
print          "UEF rate={rate:.12g} fs^-1; target Hencky strain={strain:g}; steps={steps}"
run            {steps}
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


def submit_script(case_id, walltime, memory):
    return f"""#!/bin/bash -l
#SBATCH --job-name={case_id[:22]}
#SBATCH --account=jayaraman_lab
#SBATCH --partition=standard
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --mem={memory}
#SBATCH --time={walltime}
#SBATCH --output=slurm-%j.out
#SBATCH --error=slurm-%j.err

set -euo pipefail
cd "${{SLURM_SUBMIT_DIR:?Missing submission directory}}"
LMP_BIN="$HOME/lammps-static/bin/lmp"
test -x "$LMP_BIN"
export OMP_NUM_THREADS=10
export MKL_NUM_THREADS=1
srun --ntasks=1 --cpus-per-task=10 --cpu-bind=cores --export=ALL \
  "$LMP_BIN" -sf omp -pk omp 10 -in in.uef \
  -log "log.${{SLURM_JOB_ID}}.lammps" -screen "screen.${{SLURM_JOB_ID}}.lammps"
"""


def continuation_input(restart, rate, delta_strain=1.0, table_prefix="../../potentials"):
    half = -0.5 * rate
    steps = int(round(delta_strain / (rate * DT)))
    return f"""units          real
atom_style     molecular
boundary       p p p
read_restart   {restart}
special_bonds  lj 0.0 1.0 1.0 angle yes dihedral yes
pair_coeff     1 1 {table_prefix}/CG_CG.pot_new Nonbonded_AA 11.925
pair_coeff     1 2 {table_prefix}/CG_CG.pot_new Nonbonded_AA 11.925
pair_coeff     2 2 {table_prefix}/CG_CG.pot_new Nonbonded_AA 11.925
bond_coeff     1 {table_prefix}/pe4_bond_opls.txt Bonded_b1
angle_coeff    1 {table_prefix}/pe4_angle_opls.txt Angle_ang
neighbor       2.0 bin
neigh_modify   every 1 delay 0 check yes
comm_modify    vel yes
timestep       {DT}
thermo         100
fix            flow all nvt/uef temp 500.0 500.0 20000.0 erate {half:.12g} {half:.12g}
fix            mom all momentum 100 linear 1 1 1
thermo_style   custom step c_flow_temp c_flow_press[1] c_flow_press[2] c_flow_press[3] density lx ly lz xy xz yz
thermo_modify  flush yes
fix            flowout all ave/time 10 1 10 c_flow_temp c_flow_press[1] c_flow_press[2] c_flow_press[3] c_flow_press[4] c_flow_press[5] c_flow_press[6] file flow_stress_extension.dat
dump           cfg all cfg/uef 2000 flow_extend.*.cfg mass type xs ys zs id mol
print          "UEF continuation from strain 5; added strain={delta_strain:g}; rate={rate:.12g} fs^-1; steps={steps}"
run            {steps}
write_restart  uef_strain6.restart
undump         cfg
unfix          flowout
unfix          mom
unfix          flow
thermo_style   custom step temp press density lx ly lz
thermo_modify  flush yes
write_data     uef_strain6.data
"""


def write_case(case):
    case_id = case["case_id"]
    run_dir = ROOT / "runs" / case_id
    run_dir.mkdir(parents=True, exist_ok=True)
    if case["kind"] == "continuation":
        contents = continuation_input(case["restart"], case["rate"])
        walltime, memory = "02:00:00", "16G"
    else:
        is_512 = case["chains"] == 512
        seed_data = "size064_b02_a08.data" if is_512 else "size128_b02_a08.data"
        contents = forcefield(f"../../seeds/{seed_data}", is_512, case["velocity_seed"])
        contents += uef_body(case["rate"], case["target_strain"])
        walltime, memory = ("24:00:00", "32G") if is_512 else ("08:00:00", "16G")
    (run_dir / "in.uef").write_text(contents)
    (run_dir / "submit.slurm").write_text(submit_script(case_id, walltime, memory))
    (run_dir / "submit.slurm").chmod(0o755)


def preflight_forcefield(data_path):
    return f"""units          real
atom_style     molecular
boundary       p p p
read_data      {data_path} nocoeff
replicate      2 2 2
special_bonds  lj 0.0 1.0 1.0 angle yes dihedral yes
pair_style     table spline 1000
pair_coeff     1 1 ../potentials/CG_CG.pot_new Nonbonded_AA 11.925
pair_coeff     1 2 ../potentials/CG_CG.pot_new Nonbonded_AA 11.925
pair_coeff     2 2 ../potentials/CG_CG.pot_new Nonbonded_AA 11.925
bond_style     table spline 2500
bond_coeff     1 ../potentials/pe4_bond_opls.txt Bonded_b1
angle_style    table spline 9000
angle_coeff    1 ../potentials/pe4_angle_opls.txt Angle_ang
neighbor       2.0 bin
neigh_modify   every 1 delay 0 check yes
comm_modify    vel yes
timestep       20.0
velocity       all create 500.0 736291 mom yes rot yes dist gaussian
fix            eq all nvt temp 500.0 500.0 20000.0
run            20
unfix          eq
change_box     all triclinic
fix            flow all nvt/uef temp 500.0 500.0 20000.0 erate -2.5e-6 -2.5e-6
fix            mom all momentum 100 linear 1 1 1
thermo_style   custom step c_flow_temp c_flow_press[1] c_flow_press[2] c_flow_press[3]
run            20
write_restart  preflight_replicate.restart
"""


def main():
    (ROOT / "seeds").mkdir(parents=True, exist_ok=True)
    (ROOT / "potentials").mkdir(parents=True, exist_ok=True)
    shutil.copy2(SOURCE / "seeds_flow" / "size064_b02_a08.data", ROOT / "seeds" / "size064_b02_a08.data")
    shutil.copy2(SOURCE / "seeds_flow" / "size128_b02_a08.data", ROOT / "seeds" / "size128_b02_a08.data")
    for name in ("CG_CG.pot_new", "pe4_bond_opls.txt", "pe4_angle_opls.txt"):
        shutil.copy2(SOURCE / "potentials" / name, ROOT / "potentials" / name)

    cases = []
    serial = 0
    for label, rate, count in (("mid", MID, 8), ("low", LOW, 4), ("high", HIGH, 4)):
        for rep in range(1, count + 1):
            serial += 1
            cases.append({
                "case_id": f"n128_{label}_rep{rep:02d}", "kind": "production", "chains": 128,
                "rate": rate, "target_strain": 5.0, "velocity_seed": 51_731 + serial * 7_919,
            })
    for label, rate in (("mid", MID), ("high", HIGH)):
        for rep in range(1, 5):
            serial += 1
            cases.append({
                "case_id": f"n512_{label}_rep{rep:02d}", "kind": "production", "chains": 512,
                "rate": rate, "target_strain": 5.0, "velocity_seed": 51_731 + serial * 7_919,
            })

    continuations = (
        ("n064_mid_extend_to6", "size064_mid1p488e-6_e5", MID, 64),
        ("n096_mid_extend_to6", "size096_mid1p488e-6_e5", MID, 96),
        ("n128_mid_extend_to6", "size128_mid1p488e-6_e5", MID, 128),
        ("n128_high_extend_to6", "size128_high5e-6_e5", HIGH, 128),
    )
    for case_id, prior, rate, chains in continuations:
        restart = f"/home/4051/cg4_uef_validation_suite_20261101/runs/{prior}/uef_final.restart"
        cases.append({
            "case_id": case_id, "kind": "continuation", "chains": chains, "rate": rate,
            "start_strain": 5.0, "target_strain": 6.0, "restart": restart, "velocity_seed": "",
        })

    for case in cases:
        write_case(case)

    columns = ("case_id", "kind", "chains", "rate", "target_strain", "velocity_seed", "start_strain", "restart")
    with (ROOT / "case_table.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(cases)

    preflight = ROOT / "preflight"
    preflight.mkdir(exist_ok=True)
    (preflight / "in.replicate").write_text(preflight_forcefield("../seeds/size064_b02_a08.data"))
    (preflight / "in.extend").write_text(continuation_input(
        "/home/4051/cg4_uef_validation_suite_20261101/runs/size128_mid1p488e-6_e5/uef_final.restart", MID,
        delta_strain=0.001, table_prefix="../potentials",
    ))
    (preflight / "submit.slurm").write_text("""#!/bin/bash -l
#SBATCH --job-name=uef-check-preflight
#SBATCH --account=jayaraman_lab
#SBATCH --partition=standard
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=slurm-%j.out
#SBATCH --error=slurm-%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Missing submission directory}"
LMP_BIN="$HOME/lammps-static/bin/lmp"
test -x "$LMP_BIN"
export OMP_NUM_THREADS=10
export MKL_NUM_THREADS=1
srun --ntasks=1 --cpus-per-task=10 --cpu-bind=cores --export=ALL \
  "$LMP_BIN" -sf omp -pk omp 10 -in in.replicate -log preflight-replicate.lammps -screen preflight-replicate.screen
srun --ntasks=1 --cpus-per-task=10 --cpu-bind=cores --export=ALL \
  "$LMP_BIN" -sf omp -pk omp 10 -in in.extend -log preflight-extend.lammps -screen preflight-extend.screen
""")
    (preflight / "submit.slurm").chmod(0o755)

    submitter = ROOT / "submit_all_individually.sh"
    submitter.write_text(r"""#!/bin/bash -l
set -u
ROOT="$(cd "$(dirname "$0")" && pwd)"
MANIFEST="$ROOT/submission_manifest.tsv"
printf 'case_id\tjob_id\tstatus\n' > "$MANIFEST"
status=0
sbatch_args=(--parsable)
if [[ -n "${PREFLIGHT_JOB_ID:-}" ]]; then
  sbatch_args+=(--dependency="afterok:${PREFLIGHT_JOB_ID}")
fi
for submit_file in "$ROOT"/runs/*/submit.slurm; do
  case_dir="${submit_file%/submit.slurm}"
  case_id="${case_dir##*/}"
  if job_id="$(cd "$case_dir" && sbatch "${sbatch_args[@]}" submit.slurm 2>&1)"; then
    printf '%s\t%s\tSUBMITTED\n' "$case_id" "$job_id" | tee -a "$MANIFEST"
  else
    printf '%s\t%s\tFAILED\n' "$case_id" "$job_id" | tee -a "$MANIFEST"
    status=1
  fi
done
exit "$status"
""")
    submitter.chmod(0o755)

    (ROOT / "README.md").write_text("""# CG4 UEF validation checks, 2026-11-02

This package contains 28 separate Slurm job scripts and no array job. Every simulation requests one task, 10 CPU cores, and 10 OpenMP threads with the personal LAMMPS 2Apr2025 executable.

The 24 fresh trajectories generate unique Maxwell velocities and run 1,325,213 NVT steps (26.5 ns) for re-equilibration, collect a 2,000-step pre-flow stress baseline, then run UEF to Hencky strain 5.0. The N=128 jobs start from the reviewed 128-chain B02/A08 equilibrium data file. The N=512 jobs replicate the 64-chain cell 2 x 2 x 2, preserving a cubic starting box while making each initial box dimension about 1.59 times that of the 128-chain system. Four more jobs continue each previous strain-5 candidate to strain 6.0.

Run groups: 8 x N=128 at the middle rate, 4 x N=128 at the low rate, 4 x N=128 at the high rate, 4 x N=512 at the middle rate, 4 x N=512 at the high rate, and 4 strain-5-to-6 continuations. Each N=512 system has four times as many chains and about 1.59 times the edge length of the N=128 system.

The fresh runs record their NVT re-equilibration stress trace, baseline, UEF pressure and temperature, periodic flow-frame configurations, and final restart/data. These are validation trajectories, not independent replicas from independently constructed equilibrium configurations. The long NVT segments and unique velocity seeds reduce shared-start dependence, which still needs to be assessed in the results.
""")
    print(f"Generated {len(cases)} individual cases in {ROOT}")


if __name__ == "__main__":
    main()
