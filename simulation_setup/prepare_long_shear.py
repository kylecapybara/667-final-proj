#!/usr/bin/env python3
"""Stage strain-20 pilot shear for linear and low/high branch cases."""
import argparse
import csv
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RATE_S = 1.48817572082e9
RATE_FS = RATE_S / 1e15
BASE_FINAL_STEP = 1436011
EXTENSION_ROUNDS = 3
BRANCH_CASES = (
    ("aim1", "cg4_shear_aim1_b01_a08"),
    ("aim1", "cg4_shear_aim1_b04_a24"),
    ("aim2", "cg4_shear_aim2_b01_a08"),
    ("aim2", "cg4_shear_aim2_b04_a24"),
)


def build_input(run_id, dt, ext_steps, preflight=False):
    nominal_baseline_steps = int(round(40000.0 / dt))
    extension_end = BASE_FINAL_STEP + ext_steps
    # Align the baseline endpoint to step mod 10 == 1, so the last ave/time
    # sample is exactly one step before flow begins for every restart.
    baseline_steps = nominal_baseline_steps + ((1 - (extension_end + nominal_baseline_steps) % 10) % 10)
    flow_steps = int(math.ceil(20.0 / (RATE_FS * dt)))
    flow_start = extension_end + baseline_steps
    old_restart = f"../../extension3_cases/{run_id}/extension3_final.restart"
    table = "../../../../potentials/CG_CG.pot_new"
    bond = "../../../../potentials/pe4_bond_opls.txt"
    angle = "../../../../potentials/pe4_angle_opls.txt"
    if preflight:
        flow_steps = 100
    flow_rate = f"{RATE_FS:.12g}"
    return f"""# Planar xy SLLOD shear, continuing from the equilibrated extension restart.
# Rate {RATE_S:.11g} s^-1 = {flow_rate} fs^-1; target Hencky-like shear strain 20.
units          real
atom_style     molecular
read_restart   {old_restart}
special_bonds  lj 0.0 1.0 1.0 angle yes dihedral yes
pair_style     table spline 1000
pair_coeff     1 1 {table} Nonbonded_AA 11.925
pair_coeff     1 2 {table} Nonbonded_AA 11.925
pair_coeff     2 2 {table} Nonbonded_AA 11.925
bond_style     table spline 2500
bond_coeff     1 {bond} Bonded_b1
angle_style    table spline 9000
angle_coeff    1 {angle} Angle_ang
neighbor       2.0 bin
neigh_modify   every 1 delay 0 check yes
comm_modify    vel yes
timestep       {dt:.1f}

thermo         100
compute        Tbase all temp
compute        Pbase all pressure Tbase
thermo_style   custom step c_Tbase c_Pbase[1] c_Pbase[2] c_Pbase[3] c_Pbase[4] density
thermo_modify  flush yes
fix            base all nvt temp 500.0 500.0 20000.0
fix            baseout all ave/time 10 1 10 c_Tbase c_Pbase[1] c_Pbase[2] c_Pbase[3] c_Pbase[4] c_Pbase[5] c_Pbase[6] file baseline_stress.dat
run            {baseline_steps}
unfix          baseout
unfix          base
uncompute      Pbase
uncompute      Tbase

change_box     all triclinic
fix            deform all deform 1 xy erate {flow_rate} remap v units box flip yes
fix            flow all nvt/sllod temp 500.0 500.0 20000.0
fix            mom all momentum 100 linear 1 1 1
compute        Pflow all pressure flow_temp
variable       shear_strain equal (step-{flow_start})*{flow_rate}*{dt:.1f}
thermo_style   custom step c_flow_temp c_Pflow[1] c_Pflow[2] c_Pflow[3] c_Pflow[4] c_Pflow[5] c_Pflow[6] density lx ly lz xy v_shear_strain
thermo_modify  flush yes
fix            flowout all ave/time 100 1 100 c_flow_temp c_Pflow[1] c_Pflow[2] c_Pflow[3] c_Pflow[4] c_Pflow[5] c_Pflow[6] file long_shear_stress.dat
run            {flow_steps}
unfix          flowout
unfix          mom
uncompute      Pflow
unfix          flow
unfix          deform
thermo_style   custom step temp press density lx ly lz xy
thermo_modify  flush yes
write_restart  {"shear_preflight.restart" if preflight else "long_shear_final.restart"}
"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dt", type=int, choices=(10, 20), required=True)
    args = parser.parse_args()
    base = ROOT / "long_shear_cases"
    if base.exists():
        raise SystemExit(f"Refusing to overwrite staged runs: {base}")
    base.mkdir()
    with (ROOT / "extension_case_table.csv").open(newline="") as f:
        all_rows = list(csv.DictReader(f))
    by_id = {row["run_id"]: row for row in all_rows}
    selected = ["cg4_shear_linear_r01", "cg4_shear_linear_r02", "cg4_shear_linear_r03"]
    for _, stem in BRANCH_CASES:
        selected.extend(stem + f"_r{rep:02d}" for rep in (1, 2, 3))
    review_path = ROOT / "extension3_stationarity.csv"
    if not review_path.is_file():
        raise SystemExit("Refusing to stage shear before the relaxation stationarity review exists.")
    with review_path.open(newline="") as f:
        reviewed = {row["run_id"]: row for row in csv.DictReader(f)}
    unstationary = [run_id for run_id in selected
                    if run_id not in reviewed or reviewed[run_id]["combined_screen_pass"] != "1"]
    if unstationary:
        raise SystemExit("Refusing to stage shear: selected cases failed or lack the combined stationarity screen: "
                         + ", ".join(unstationary))
    ext_steps = EXTENSION_ROUNDS * 1325213 * 20 // args.dt
    rows = []
    for run_id in selected:
        source = by_id[run_id]
        dest = base / run_id
        dest.mkdir()
        (dest / "in.shear_long").write_text(build_input(run_id, args.dt, ext_steps))
        rows.append({key: source[key] for key in source})
        rows[-1].update({"timestep_fs": args.dt, "target_strain_long": 20.0,
                         "baseline_steps_long": int(round(40000.0 / args.dt)) +
                         ((1 - (BASE_FINAL_STEP + ext_steps +
                                int(round(40000.0 / args.dt))) % 10) % 10),
                         "long_flow_steps": int(math.ceil(20.0 / (RATE_FS * args.dt))),
                         "rate_fs-1": RATE_FS})
    (base / "cg4_shear_linear_r01" / "in.shear_preflight").write_text(
        build_input("cg4_shear_linear_r01", args.dt, ext_steps, preflight=True))
    fields = list(rows[0])
    with (ROOT / "long_shear_manifest.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    (ROOT / "long_shear_case_dirs.txt").write_text("\n".join(selected) + "\n")
    (ROOT / "logs").mkdir(exist_ok=True)
    head = """#!/bin/bash -l
#SBATCH --account=jayaraman_lab
#SBATCH --partition=standard
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=10
#SBATCH --ntasks-per-node=10
#SBATCH --cpus-per-task=1
#SBATCH --mem=24G
"""
    common = """set -o pipefail
cd "$SLURM_SUBMIT_DIR"
set +e
vpkg_require lammps
status=$?
set -e
test "$status" -eq 0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
"""
    (ROOT / "submit_shear_preflight.slurm").write_text(
        head + """#SBATCH --job-name=cg4-long-shear-check
#SBATCH --time=00:30:00
#SBATCH --output=logs/long-shear-preflight-%j.out
#SBATCH --error=logs/long-shear-preflight-%j.err
""" + common + """cd "$SLURM_SUBMIT_DIR/long_shear_cases/cg4_shear_linear_r01"
srun --mpi=pmix_v2 --export=ALL --ntasks=10 --ntasks-per-node=10 \
 --cpus-per-task=1 --cpu-bind=cores "$(command -v lmp)" -in in.shear_preflight \
 -log "log.long_shear_preflight.$SLURM_JOB_ID.lammps" -screen "screen.long_shear_preflight.$SLURM_JOB_ID.lammps"
""")
    (ROOT / "submit_long_shear_array.slurm").write_text(
        head + """#SBATCH --job-name=cg4-long-shear
#SBATCH --time=04:00:00
#SBATCH --array=0-14%2
#SBATCH --output=logs/long-shear-%A_%a.out
#SBATCH --error=logs/long-shear-%A_%a.err
""" + common + """case_name=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$SLURM_SUBMIT_DIR/long_shear_case_dirs.txt")
test -n "$case_name"
cd "$SLURM_SUBMIT_DIR/long_shear_cases/$case_name"
test -s "../../extension3_cases/$case_name/extension3_final.restart"
srun --mpi=pmix_v2 --export=ALL --ntasks=10 --ntasks-per-node=10 \
 --cpus-per-task=1 --cpu-bind=cores "$(command -v lmp)" -in in.shear_long \
 -log "log.long_shear.$SLURM_JOB_ID.lammps" -screen "screen.long_shear.$SLURM_JOB_ID.lammps"
""")
    (ROOT / "submit_long_shear_analysis.slurm").write_text("""#!/bin/bash -l
#SBATCH --account=jayaraman_lab
#SBATCH --partition=standard
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --job-name=cg4-long-shear-analysis
#SBATCH --output=logs/long-shear-analysis-%j.out
#SBATCH --error=logs/long-shear-analysis-%j.err
set -o pipefail
cd "$SLURM_SUBMIT_DIR"
set +e
vpkg_require lammps
status=$?
set -e
test "$status" -eq 0
python analyze_long_shear.py
""")
    print("Staged %d strain-20 shear runs: linear plus low/high branching conditions in both aims." % len(rows))


if __name__ == "__main__":
    main()
