#!/usr/bin/env python3
"""Stage one equal-physical-time full-potential extension for all 51 cases."""
import argparse
import csv
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OLD = "cg4_shear_branching_20261111"
DPD_GAMMA = 292.02013677
DPD_CUTOFF = 5.625
BASE_EXTENSION_STEPS_20FS = 1325213


def write_input(run_id, dt, seed, preflight=False):
    table = "../../../../potentials/CG_CG.pot_new"
    bond = "../../../../potentials/pe4_bond_opls.txt"
    angle = "../../../../potentials/pe4_angle_opls.txt"
    restart = f"../../../{run_id}/relaxed_final.restart"
    coeffs = []
    for a in (1, 2):
        for b in range(a, 3):
            coeffs.extend([
                f"pair_coeff     {a} {b} table {table} Nonbonded_AA 11.925",
                f"pair_coeff     {a} {b} dpd/tstat {DPD_GAMMA:.8f} {DPD_CUTOFF:.3f}",
            ])
    if preflight:
        run_steps = 100
        dump_cmds = ""
        restart_cmds = "write_restart  extension_preflight.restart"
        dump_note = "# Compatibility preflight only; not an equilibration interval."
    else:
        run_steps = BASE_EXTENSION_STEPS_20FS * 20 // dt
        dump_every = 20000 if dt == 20 else 40000
        checkpoint_every = 50000 if dt == 20 else 100000
        dump_cmds = f"""restart        {checkpoint_every} restart.extension.*.bin
+dump           extension all custom {dump_every} dump.extension.lammpstrj id mol type x y z ix iy iz
+dump_modify    extension sort id
+"""
        restart_cmds = "write_data     extension_final.data\nwrite_restart  extension_final.restart"
        dump_note = "# Balanced 26.50426 ns full-potential extension; dump cadence is 0.4 ns."
    dump_cmds = dump_cmds.replace("\n+", "\n")
    run_cmd = f"run            {run_steps}"
    return f"""# Continue the completed relaxation without overwriting its restart or logs.
+units          real
+atom_style     molecular
+read_restart   {restart}
+special_bonds  lj 0.0 1.0 1.0 angle yes dihedral yes
+pair_style     hybrid/overlay table spline 1000 dpd/tstat 500.0 500.0 {DPD_CUTOFF:.3f} {seed}
+{chr(10).join(coeffs)}
+bond_style     table spline 2500
+bond_coeff     1 {bond} Bonded_b1
+angle_style    table spline 9000
+angle_coeff    1 {angle} Angle_ang
+neighbor       2.0 bin
+neigh_modify   every 1 delay 0 check yes
+comm_modify    vel yes
+timestep       {dt:.1f}
+fix            integ all nve
+thermo         1000
+thermo_style   custom step temp etotal press density pxx pyy pzz pxy lx ly lz
+thermo_modify  flush yes
+{dump_note}
+{dump_cmds}{run_cmd}
+unfix          integ
+{restart_cmds}
+""".replace("\n+", "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dt", type=int, choices=(10, 20), required=True)
    args = parser.parse_args()
    cases = ROOT / "extension_cases"
    if cases.exists():
        raise SystemExit(f"Refusing to replace staged outputs: {cases}")
    cases.mkdir()
    with (ROOT.parent / OLD / "case_table.csv").open(newline="") as f:
        manifest = list(csv.DictReader(f))
    dirs = []
    for index, row in enumerate(manifest):
        run_id = row["run_id"]
        dest = cases / run_id
        dest.mkdir()
        seed = 6710000 + index
        (dest / "in.extension").write_text(write_input(run_id, args.dt, seed))
        dirs.append(run_id)
    first = cases / "cg4_shear_linear_r01"
    (first / "in.extension_preflight").write_text(
        write_input("cg4_shear_linear_r01", args.dt, 6799000, preflight=True))
    shutil.copy2(ROOT.parent / OLD / "case_table.csv", ROOT / "extension_case_table.csv")
    (ROOT / "extension_case_dirs.txt").write_text("\n".join(dirs) + "\n")
    (ROOT / "logs").mkdir(exist_ok=True)
    common = """set -o pipefail
cd "$SLURM_SUBMIT_DIR"
set +e
vpkg_require lammps
status=$?
set -e
test "$status" -eq 0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
"""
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
    (ROOT / "submit_extension_preflight.slurm").write_text(
        head + """#SBATCH --job-name=cg4-ext-preflight
#SBATCH --time=00:30:00
#SBATCH --output=logs/ext-preflight-%j.out
#SBATCH --error=logs/ext-preflight-%j.err
""" + common + """python -m py_compile "$SLURM_SUBMIT_DIR/analyze_extension.py"
cd "$SLURM_SUBMIT_DIR/extension_cases/cg4_shear_linear_r01"
srun --mpi=pmix_v2 --export=ALL --ntasks=10 --ntasks-per-node=10 \
 --cpus-per-task=1 --cpu-bind=cores "$(command -v lmp)" -in in.extension_preflight \
 -log "log.extension_preflight.$SLURM_JOB_ID.lammps" -screen "screen.extension_preflight.$SLURM_JOB_ID.lammps"
""")
    (ROOT / "submit_extension_array.slurm").write_text(
        head + """#SBATCH --job-name=cg4-relax-extend
#SBATCH --time=12:00:00
#SBATCH --array=0-50%2
#SBATCH --output=logs/extend-%A_%a.out
#SBATCH --error=logs/extend-%A_%a.err
""" + common + """case_name=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$SLURM_SUBMIT_DIR/extension_case_dirs.txt")
test -n "$case_name"
cd "$SLURM_SUBMIT_DIR/extension_cases/$case_name"
test -s "../../../$case_name/relaxed_final.restart"
srun --mpi=pmix_v2 --export=ALL --ntasks=10 --ntasks-per-node=10 \
 --cpus-per-task=1 --cpu-bind=cores "$(command -v lmp)" -in in.extension \
 -log "log.extension.$SLURM_JOB_ID.lammps" -screen "screen.extension.$SLURM_JOB_ID.lammps"
""")
    (ROOT / "submit_extension_analysis.slurm").write_text("""#!/bin/bash -l
#SBATCH --account=jayaraman_lab
#SBATCH --partition=standard
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --job-name=cg4-ext-review
#SBATCH --output=logs/ext-review-%j.out
#SBATCH --error=logs/ext-review-%j.err
set -o pipefail
cd "$SLURM_SUBMIT_DIR"
set +e
vpkg_require lammps
status=$?
set -e
test "$status" -eq 0
python analyze_extension.py
""")
    readme = ROOT / "README.md"
    with readme.open("a") as f:
        f.write(f"""

## Relaxation extension staged at {args.dt} fs

All 51 replicas continue from relaxed_final.restart under the unchanged
500 K DPD/tstat plus full tabulated CG4 model. Each receives 26.50426 ns of
additional physical time. Structure dumps are spaced by 0.4 ns, and restart
checkpoints are written every 1 ns. The old campaign files remain untouched.
Run submit_extension_preflight.slurm first; submit the 51-case array only after
the preflight succeeds. Analyze the full trajectory history using
submit_extension_analysis.slurm after the array completes.
""")
    print(f"Staged 51 equal-duration continuation cases at dt={args.dt} fs.")


if __name__ == "__main__":
    main()
