#!/usr/bin/env python3
"""Stage matched-duration DPD temperature diagnostics for two CG4 melts."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OLD = "cg4_shear_branching_20261111"
CASES = [
    ("cg4_shear_linear_r01", "linear"),
    ("cg4_shear_aim1_b02_a08_r01", "branched_2x8"),
]
GAMMA = 292.02013677
DPD_CUTOFF = 5.625
SEED_BASE = 6699100


def input_text(run_id, dt, seed):
    burn = 25000 if dt == 20 else 50000
    measure = 500000 if dt == 20 else 1000000
    sample = 250 if dt == 20 else 500
    repeat = 20
    frequency = sample * repeat
    restart = f"../../../{run_id}/relaxed_final.restart"
    table = "../../../../potentials/CG_CG.pot_new"
    bond = "../../../../potentials/pe4_bond_opls.txt"
    angle = "../../../../potentials/pe4_angle_opls.txt"
    coeffs = []
    for a in (1, 2):
        for b in range(a, 3):
            coeffs += [
                f"pair_coeff     {a} {b} table {table} Nonbonded_AA 11.925",
                f"pair_coeff     {a} {b} dpd/tstat {GAMMA:.8f} {DPD_CUTOFF:.3f}",
            ]
    return f"""# DPD/tstat temperature diagnostic from the completed relaxation restart.
# Matched 0.5 ns burn-in plus 10 ns measurement at 20 fs and 10 fs.
units          real
atom_style     molecular
read_restart   {restart}
special_bonds  lj 0.0 1.0 1.0 angle yes dihedral yes
pair_style     hybrid/overlay table spline 1000 dpd/tstat 500.0 500.0 {DPD_CUTOFF:.3f} {seed}
{chr(10).join(coeffs)}
bond_style     table spline 2500
bond_coeff     1 {bond} Bonded_b1
angle_style    table spline 9000
angle_coeff    1 {angle} Angle_ang
neighbor       2.0 bin
neigh_modify   every 1 delay 0 check yes
comm_modify    vel yes
timestep       {dt:.1f}
compute        T all temp
fix            integ all nve
thermo         1000
thermo_style   custom step c_T pe ke etotal press density
thermo_modify  temp T flush yes
run            {burn}
fix            Tave all ave/time {sample} {repeat} {frequency} c_T file temperature_blocks.dat
run            {measure}
unfix          Tave
write_restart  diagnostic_final.restart
"""


def main():
    cases_root = ROOT / "thermostat_cases"
    cases_root.mkdir(parents=True, exist_ok=True)
    rows, dirs = [], []
    for run_id, label in CASES:
        for dt in (20, 10):
            name = f"{label}_dt{dt}"
            dest = cases_root / name
            dest.mkdir(exist_ok=False)
            seed = SEED_BASE + len(rows)
            (dest / "in.temperature").write_text(input_text(run_id, dt, seed))
            rows.append({"case": name, "source_run": run_id, "label": label,
                         "timestep_fs": dt, "burn_steps": 25000 if dt == 20 else 50000,
                         "measurement_steps": 500000 if dt == 20 else 1000000,
                         "measurement_ns": 10, "dpd_seed": seed})
            dirs.append(name)
    with (ROOT / "thermostat_diagnostic_manifest.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (ROOT / "thermostat_case_dirs.txt").write_text("\n".join(dirs) + "\n")
    (ROOT / "logs").mkdir(exist_ok=True)
    (ROOT / "submit_temperature_array.slurm").write_text("""#!/bin/bash -l
#SBATCH --account=jayaraman_lab
#SBATCH --partition=standard
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=10
#SBATCH --ntasks-per-node=10
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --job-name=cg4-dpd-temp
#SBATCH --array=0-3%2
#SBATCH --output=logs/temp-%A_%a.out
#SBATCH --error=logs/temp-%A_%a.err
set -o pipefail
cd "$SLURM_SUBMIT_DIR"
set +e
vpkg_require lammps
status=$?
set -e
test "$status" -eq 0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
case_name=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$SLURM_SUBMIT_DIR/thermostat_case_dirs.txt")
test -n "$case_name"
cd "$SLURM_SUBMIT_DIR/thermostat_cases/$case_name"
srun --mpi=pmix_v2 --export=ALL --ntasks=10 --ntasks-per-node=10 \
 --cpus-per-task=1 --cpu-bind=cores "$(command -v lmp)" -in in.temperature \
 -log "log.temperature.$SLURM_JOB_ID.lammps" -screen "screen.temperature.$SLURM_JOB_ID.lammps"
""")
    (ROOT / "README.md").write_text("""# CG4 shear follow-up, 2026-11-14

This follow-up keeps the completed 2026-11-11 campaign unchanged. It is staged to
resolve the temperature offset and review the supplied table warning, extend all
51 full-potential relaxations in balanced chunks, then run a strain-20 shear pilot
on a small set of equilibrated conditions if the stationarity review supports it.

## Thermostat diagnostic

Two completed restarts are compared at 20 fs and 10 fs: the linear control and
the two-branch, 8-bead-arm aim-1 case. Each run uses the existing full CG4 table
plus DPD/tstat at a 500 K target, with a 0.5 ns burn-in and 10 ns measurement.
Temperatures are averaged in 100 ps blocks. The diagnostic does not edit any
source potential. See `thermostat_diagnostic_manifest.csv` and
`submit_temperature_array.slurm`.

## Follow-up decision gates

The relaxation extension timestep and step count will be chosen after the
matched-time diagnostic. All 51 structures will receive the same added physical
time and force field. Structural trends will be reviewed across the original
relaxation and extension before selecting flow starts. The longer xy-shear pilot
will hold 1.48817572082e9 s^-1 and target strain 20, with three replicas for the
linear control and low/high arm/branch conditions in each comparison aim.
""")
    print("Staged four matched-duration temperature diagnostics.")

if __name__ == "__main__":
    main()
