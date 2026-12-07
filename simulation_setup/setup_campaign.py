#!/usr/bin/env python3
"""Generate matched-mass and matched-backbone CG4 steady-shear cases."""
import csv, math, re, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RUNS = ROOT.parent
TEMPLATE = RUNS / "cg4_sparse_short_32chain_relax"
NCHAINS, NBACKBONE, NREPLICAS = 32, 192, 3
RATE_S = 1.48817572082e9
RATE_FS = RATE_S / 1e15
DT = 20.0
TARGET_STRAIN = 10.0
FLOW_STEPS = math.ceil(TARGET_STRAIN / (RATE_FS * DT))
# The staged full relaxations end at step 1,436,011; the 2,000-step baseline
# precedes shear. Keep this start step aligned with the in.full relaxation run.
SHEAR_FLOW_START_STEP = 1438011
BASE_SEED = 6675100


def once(text, pattern, value):
    out, n = re.subn(pattern, lambda _: value, text, count=1, flags=re.M)
    if n != 1:
        raise RuntimeError(f"Expected one match for {pattern!r}, got {n}")
    return out


def cases():
    out = [{"name": "cg4_shear_linear", "aim": "shared_linear_control",
            "branches": 0, "arm": 0, "backbone": 192, "total": 192}]
    for aim in ("aim1", "aim2"):
        for n in (1, 2, 3, 4):
            for arm in (8, 24):
                bb = 192 - n * arm if aim == "aim1" else 192
                out.append({"name": f"cg4_shear_{aim}_b{n:02d}_a{arm:02d}",
                            "aim": aim, "branches": n, "arm": arm,
                            "backbone": bb, "total": bb + n * arm})
    return out


def branch_points(nbb, n):
    if n == 0:
        return ()
    pts = tuple(round((i + 1) * nbb / (n + 1)) - 1 for i in range(n))
    if len(set(pts)) != n or min(pts) < 1 or max(pts) >= nbb - 1:
        raise ValueError(f"Invalid branch positions: {pts}")
    return pts


def shear_input():
    return f"""# Planar Couette xy shear at the selected midpoint rate.
# {RATE_S:.11g} s^-1 = {RATE_FS:.12g} fs^-1 in LAMMPS units real.
units          real
atom_style     molecular
read_restart   relaxed_final.restart
special_bonds  lj 0.0 1.0 1.0 angle yes dihedral yes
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
timestep       {DT:.1f}

# Baseline Pxy before applying shear.
thermo         100
compute        Tbase all temp
compute        Pbase all pressure Tbase
thermo_style   custom step c_Tbase c_Pbase[1] c_Pbase[2] c_Pbase[3] c_Pbase[4] density
thermo_modify  flush yes
fix            base all nvt temp 500.0 500.0 20000.0
fix            baseout all ave/time 10 1 10 c_Tbase c_Pbase[1] c_Pbase[2] c_Pbase[3] c_Pbase[4] c_Pbase[5] c_Pbase[6] file baseline_stress.dat
run            2000
unfix          baseout
unfix          base
uncompute      Pbase
uncompute      Tbase

change_box     all triclinic
fix            deform all deform 1 xy erate {RATE_FS:.12g} remap v units box flip yes
fix            flow all nvt/sllod temp 500.0 500.0 20000.0
fix            mom all momentum 100 linear 1 1 1
compute        Pflow all pressure flow_temp
variable       shear_strain equal (step-{SHEAR_FLOW_START_STEP})*{RATE_FS:.12g}*{DT:.1f}
thermo_style   custom step c_flow_temp c_Pflow[1] c_Pflow[2] c_Pflow[3] c_Pflow[4] c_Pflow[5] c_Pflow[6] density lx ly lz xy v_shear_strain
thermo_modify  flush yes
fix            flowout all ave/time 100 1 100 c_flow_temp c_Pflow[1] c_Pflow[2] c_Pflow[3] c_Pflow[4] c_Pflow[5] c_Pflow[6] file shear_stress.dat
print          "FLOW: xy shear rate {RATE_FS:.12g} fs^-1; target strain {TARGET_STRAIN:g}"
run            {FLOW_STEPS}
unfix          flowout
unfix          mom
uncompute      Pflow
unfix          flow
unfix          deform
thermo_style   custom step temp press density lx ly lz xy
thermo_modify  flush yes
write_restart  shear_final.restart
write_data     shear_final.data
"""


def prepare_one(a, replica, i):
    runid = f"{a['name']}_r{replica:02d}"
    pts = branch_points(a["backbone"], a["branches"])
    dest = RUNS / runid
    if dest.exists():
        raise FileExistsError(f"Refusing to overwrite {dest}")
    dest.mkdir()
    seed = BASE_SEED + i * 100
    build = (TEMPLATE / "build_data.py").read_text()
    for p, v in (
        (r"^SEED = \d+$", f"SEED = {seed}"),
        (r"^NCHAINS = \d+$", f"NCHAINS = {NCHAINS}"),
        (r"^NBEADS = \d+$", f"NBEADS = {a['total']}"),
        (r"^NBACKBONE = \d+$", f"NBACKBONE = {a['backbone']}"),
        (r"^ARM_LENGTH = \d+$", f"ARM_LENGTH = {a['arm']}"),
        (r"^BRANCH_POINTS = .*?$", f"BRANCH_POINTS = {branch_points(a['backbone'], a['branches'])!r}"),
    ):
        build = once(build, p, v)
    (dest / "build_data.py").write_text(build.replace(
        "CG4 sparse-short comb; 32 chains;", f"CG4 {a['aim']}; 32 chains;"))
    prep = (TEMPLATE / "prepare_inputs.py").read_text()
    for key, val in (("DPD_SEED", seed + 1), ("PREFLIGHT_SEED", seed + 2),
                     ("VELOCITY_SEED", seed + 3)):
        prep = once(prep, rf"^{key} = \d+$", f"{key} = {val}")
    (dest / "prepare_inputs.py").write_text(prep)
    for filename in ("build_data.py", "prepare_inputs.py"):
        (dest / filename).chmod(0o755)
    built = subprocess.run([sys.executable, "build_data.py"], cwd=dest, check=True,
                           capture_output=True, text=True)
    (dest / "build_data_summary.txt").write_text(built.stdout)
    subprocess.run([sys.executable, "prepare_inputs.py"], cwd=dest, check=True,
                   stdout=subprocess.DEVNULL)
    (dest / "in.shear").write_text(shear_input())
    (dest / "in.full").write_text((dest / "in.full").read_text().replace(
        "# CG4 sparse-short comb, 32 chains", f"# CG4 {a['aim']} topology, replica {replica}"))
    if runid == "cg4_shear_linear_r01":
        p = dest / "in.preflight"
        p.write_text(p.read_text() + f"""
# Short compute-node xy-SLLOD compatibility check.
unfix          integ
pair_style     table spline 1000
pair_coeff     1 1 ../../potentials/CG_CG.pot_new Nonbonded_AA 11.925
pair_coeff     1 2 ../../potentials/CG_CG.pot_new Nonbonded_AA 11.925
pair_coeff     2 2 ../../potentials/CG_CG.pot_new Nonbonded_AA 11.925
undump         trj
change_box     all triclinic
fix            shear_deform all deform 1 xy erate {RATE_FS:.12g} remap v units box flip yes
fix            shear_flow all nvt/sllod temp 500.0 500.0 20000.0
fix            shear_mom all momentum 100 linear 1 1 1
compute        shear_press all pressure shear_flow_temp
thermo_style   custom step c_shear_flow_temp c_shear_press[1] c_shear_press[2] c_shear_press[3] c_shear_press[4] density xy
thermo_modify  flush yes
run            100
uncompute      shear_press
unfix          shear_mom
unfix          shear_flow
unfix          shear_deform
thermo_style   custom step temp press density lx ly lz xy
write_restart  preflight_shear_final.restart
""")
    comparison = ("Fixed total beads: arms replace backbone beads." if a["aim"] == "aim1"
                  else "Fixed backbone: arms increase total chain length." if a["aim"] == "aim2"
                  else "Shared linear baseline for both aims.")
    (dest / "protocol.md").write_text(
        f"# {runid}\n\n- Aim: {a['aim']}. {comparison}\n"
        f"- {a['branches']} branches × {a['arm']} beads; backbone {a['backbone']}; "
        f"total {a['total']} beads/chain.\n- 32 chains, 500 K, density 0.72 g/cm³, 20 fs.\n"
        f"- Rate {RATE_S:.11g} s⁻¹ ({RATE_FS:.12g} fs⁻¹), target strain 10, "
        f"{FLOW_STEPS:,} shear steps.\n- Replica {replica}; topology seed {seed}; "
        f"zero-based backbone branch indices {pts}; density {100*a['branches']/a['backbone']:.4g} branch points/100 backbone beads.\n"
        "Branch points are evenly spaced. Review relaxation stationarity before using the restart.\n"
        "- Project bead-mass, pair-table, and branch-angle assumptions remain.\n")
    mass = re.search(r"total molar mass ([0-9.]+) g/mol", built.stdout)
    if not mass:
        raise RuntimeError(f"Could not extract mass for {runid}")
    return {"run_id": runid, "aim": a["aim"], "branches": a["branches"],
            "arm_beads": a["arm"], "backbone_beads": a["backbone"],
            "beads_per_chain": a["total"], "chains": NCHAINS, "replica": replica,
            "branchpoint_backbone_indices_0based": ";".join(map(str, pts)),
            "branch_points_per_100_backbone_beads": 100*a["branches"]/a["backbone"],
            "branch_bead_fraction": a["branches"]*a["arm"]/a["total"],
            "molar_mass_g_mol_chain": float(mass.group(1)) / NCHAINS,
            "topology_seed": seed, "rate_s-1": RATE_S, "rate_fs-1": RATE_FS,
            "target_strain": TARGET_STRAIN, "flow_steps": FLOW_STEPS}


def slurm_files():
    names = sorted(p.name for p in RUNS.glob("cg4_shear_*_r[0-9][0-9]"))
    (ROOT / "case_dirs.txt").write_text("\n".join(names) + "\n")
    (ROOT / "logs").mkdir(exist_ok=True)
    common = """set -o pipefail
cd "$SLURM_SUBMIT_DIR"
set +e
vpkg_require lammps
status=$?
set -e
test "$status" -eq 0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
case_name=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$SLURM_SUBMIT_DIR/case_dirs.txt")
test -n "$case_name"
cd "$SLURM_SUBMIT_DIR/../$case_name"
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
    relax = head + """#SBATCH --job-name=cg4-shear-relax
#SBATCH --time=12:00:00
#SBATCH --output=logs/relax-%A_%a.out
#SBATCH --error=logs/relax-%A_%a.err
""" + common + """srun --mpi=pmix_v2 --export=ALL --ntasks=10 --ntasks-per-node=10 \\
 --cpus-per-task=1 --cpu-bind=cores "$(command -v lmp)" -in in.full \\
 -log "log.full.$SLURM_JOB_ID.lammps" -screen "screen.full.$SLURM_JOB_ID.lammps"
"""
    shear = head + """#SBATCH --job-name=cg4-shear-flow
#SBATCH --time=04:00:00
#SBATCH --output=logs/shear-%A_%a.out
#SBATCH --error=logs/shear-%A_%a.err
""" + common + """test -s relaxed_final.restart
srun --mpi=pmix_v2 --export=ALL --ntasks=10 --ntasks-per-node=10 \\
 --cpus-per-task=1 --cpu-bind=cores "$(command -v lmp)" -in in.shear \\
 -log "log.shear.$SLURM_JOB_ID.lammps" -screen "screen.shear.$SLURM_JOB_ID.lammps"
"""
    preflight = """#!/bin/bash -l
#SBATCH --job-name=cg4-shear-preflight
#SBATCH --account=jayaraman_lab
#SBATCH --partition=standard
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=10
#SBATCH --ntasks-per-node=10
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=logs/preflight-%j.out
#SBATCH --error=logs/preflight-%j.err
set -o pipefail
cd "$SLURM_SUBMIT_DIR/../cg4_shear_linear_r01"
set +e
vpkg_require lammps
status=$?
set -e
test "$status" -eq 0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
srun --mpi=pmix_v2 --export=ALL --ntasks=10 --ntasks-per-node=10 \\
 --cpus-per-task=1 --cpu-bind=cores "$(command -v lmp)" -in in.preflight \\
 -log "log.preflight.$SLURM_JOB_ID.lammps" -screen "screen.preflight.$SLURM_JOB_ID.lammps"
"""
    analysis = """#!/bin/bash -l
#SBATCH --job-name=cg4-shear-analyze
#SBATCH --account=jayaraman_lab
#SBATCH --partition=standard
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=logs/analyze-%j.out
#SBATCH --error=logs/analyze-%j.err
set -o pipefail
cd "$SLURM_SUBMIT_DIR"
set +e
vpkg_require lammps
status=$?
set -e
test "$status" -eq 0
python analyze_campaign_py27.py
"""
    submit_analysis = """#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
if [ "$#" -ne 1 ]; then
  echo "usage: submit_analysis.sh RELAX_ARRAY_JOB_ID" >&2
  exit 2
fi
sbatch --parsable --dependency="afterok:$1" submit_analysis.slurm
"""
    submit = """#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
pre=$(sbatch --parsable submit_preflight.slurm | cut -d ';' -f 1)
count=$(wc -l < case_dirs.txt | tr -d ' ')
relax=$(sbatch --parsable --dependency="afterok:$pre" --array="0-$((count - 1))%2" submit_relax_array.slurm | cut -d ';' -f 1)
printf 'Preflight job: %s\\nRelaxation array: %s\\n' "$pre" "$relax"
"""
    submit_shear = """#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
count=$(wc -l < case_dirs.txt | tr -d ' ')
test -s relaxation_stationarity.csv
rows=$(wc -l < relaxation_stationarity.csv | tr -d ' ')
test "$rows" -eq "$((count + 1))"
while IFS= read -r case_name; do
  test -s "../$case_name/relaxed_final.restart"
done < case_dirs.txt
printf 'Found all %s restarts and stationarity rows. Review the drift values, then confirm this shear submission.\\n' "$count"
read -r -p 'Submit shear array now? [y/N] ' answer
test "$answer" = y
sbatch --array="0-$((count - 1))%2" submit_shear_array.slurm
"""
    for filename, data in (("submit_relax_array.slurm", relax),
                           ("submit_shear_array.slurm", shear),
                           ("submit_preflight.slurm", preflight),
                           ("submit_analysis.slurm", analysis),
                           ("submit_analysis.sh", submit_analysis),
                           ("submit_campaign.sh", submit),
                           ("submit_shear_campaign.sh", submit_shear)):
        p = ROOT / filename
        p.write_text(data)
        p.chmod(0o755)


def main():
    if any(RUNS.glob("cg4_shear_*_r[0-9][0-9]")):
        raise SystemExit("Existing cg4_shear_*_rNN folder found; refusing overwrite.")
    rows = []
    for a in cases():
        for replica in range(1, NREPLICAS + 1):
            rows.append(prepare_one(a, replica, len(rows) + 1))
    with (ROOT / "case_table.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    slurm_files()
    (ROOT / "README.md").write_text(f"""# CG4 branching steady-shear campaign

Selected rate: {RATE_S:.11g} s^-1 = {RATE_FS:.12g} fs^-1 in LAMMPS units real.

Aim 1 holds total chain size at 192 beads and replaces backbone beads with arms. Aim 2 holds the backbone at 192 beads and adds arms. Both vary 1–4 evenly spaced branch points and 8- or 24-bead arms. A shared linear control anchors both aims. Each architecture has three independent topology seeds. Systems use 32 chains, 500 K, 0.72 g/cm³, and a 20 fs timestep.

The initial shear runs target strain 10 ({FLOW_STEPS:,} steps). The prior rate ladder used this numerical rate for uniaxial extension, not planar shear, and did not establish an extension plateau. This is a new xy planar shear campaign at the selected rate. Treat each response as transient until its stress drift passes the screen.

case_table.csv records topology, bead count, modeled molar mass, seeds, zero-based backbone branch-point positions, branch points per 100 backbone beads, branch bead fraction, and run rate. Aim 1 matches total bead count; the model's terminal-bead mass correction is included in the listed mass.

Transfer this folder, its sibling cg4_shear_*_rNN case folders, and potentials/ to a tree where potentials/ and runs/ are siblings. Run bash submit_campaign.sh from this folder on Caviness. It submits the compute-node preflight, then the 51 full-potential relaxations at most two at once. Run python3 analyze_campaign.py to write relaxation_stationarity.csv, then inspect the Rg and backbone end-to-end drift values. Only after reviewing those reports should you run bash submit_shear_campaign.sh. It requires one stationarity row and restart per case, then asks for explicit submission confirmation.

Project cautions about provisional bead masses, supplied pair-table force/energy consistency, and branch-point angle treatment remain.\n\nAfter shear completes, submit submit_analysis.slurm again to update the shear summaries. It writes per-run shear curves, 0.25-strain-bin averages, a final-two-strain drift screen, and replica-level summaries. The screen is a diagnostic, not an automatic steady-state claim.
""")
    print(f"Prepared {len(rows)} cases; rate={RATE_S:.11g} s^-1 ({RATE_FS:.12g} fs^-1), "
          f"strain=10, flow steps={FLOW_STEPS:,}")


if __name__ == "__main__":
    main()

