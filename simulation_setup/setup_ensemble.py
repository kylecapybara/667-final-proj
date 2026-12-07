#!/usr/bin/env python3
"""Prepare eight matched CG4 comb architectures for relaxation and extension."""

from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
RUNS = ROOT.parent
SOURCE = RUNS / "cg4_sparse_short_32chain_relax"
EXT_SOURCE = RUNS / "cg4_sparse_short_32chain_extension_wi013"
BASE_SEED = 6674100


def replace_once(text, pattern, replacement):
    updated, count = re.subn(pattern, lambda _: replacement, text, count=1, flags=re.M)
    if count != 1:
        raise RuntimeError(f"Expected one match for {pattern!r}, found {count}")
    return updated


def main():
    rows = ["# Eight-architecture CG4 extension matrix", "",
            "Matched conditions: 32 chains × 192 beads, 500 K, 0.72 g/cm³, 20 fs timestep.",
            "Each architecture gets its own initial structure and relaxation. Extension uses 5e-6 fs⁻¹ to Hencky strain 1.5.", "",
            "| Case | Branch points/chain | Side-arm beads | Backbone beads | Box (Å) |", "|---|---:|---:|---:|---:|"]
    index = 0
    for branch_count in (1, 2, 3, 4):
        for arm_length in (8, 24):
            index += 1
            name = f"cg4_arch_b{branch_count:02d}_a{arm_length:02d}"
            case = RUNS / name
            case.mkdir(parents=True, exist_ok=True)
            nbackbone = 192 - branch_count * arm_length
            points = tuple(round((i + 1) * nbackbone / (branch_count + 1)) - 1
                           for i in range(branch_count))
            seed = BASE_SEED + index * 100

            builder = (SOURCE / "build_data.py").read_text()
            builder = replace_once(builder, r"^SEED = \d+$", f"SEED = {seed}")
            builder = replace_once(builder, r"^NBACKBONE = \d+$", f"NBACKBONE = {nbackbone}")
            builder = replace_once(builder, r"^ARM_LENGTH = \d+$", f"ARM_LENGTH = {arm_length}")
            builder = replace_once(builder, r"^BRANCH_POINTS = .*?$", f"BRANCH_POINTS = {points!r}")
            builder = replace_once(builder, r'^        f\.write\("CG4 sparse-short comb melt; 32 chains; angle-table phantom-chain initializer\\n\\n"\)$',
                                   f'        f.write("CG4 comb; 32 chains; {branch_count} branch points; {arm_length}-bead arms\\n\\n")')
            (case / "build_data.py").write_text(builder)
            (case / "build_data.py").chmod(0o755)

            prep = (SOURCE / "prepare_inputs.py").read_text()
            prep = replace_once(prep, r"^DPD_SEED = \d+$", f"DPD_SEED = {seed + 1}")
            prep = replace_once(prep, r"^PREFLIGHT_SEED = \d+$", f"PREFLIGHT_SEED = {seed + 2}")
            prep = replace_once(prep, r"^VELOCITY_SEED = \d+$", f"VELOCITY_SEED = {seed + 3}")
            (case / "prepare_inputs.py").write_text(prep)
            (case / "prepare_inputs.py").chmod(0o755)

            subprocess.run([sys.executable, "build_data.py"], cwd=case, check=True,
                           stdout=subprocess.DEVNULL)
            subprocess.run([sys.executable, "prepare_inputs.py"], cwd=case, check=True,
                           stdout=subprocess.DEVNULL)

            extension = (EXT_SOURCE / "in.extensional").read_text()
            extension = extension.replace(
                "../cg4_sparse_short_32chain_relax/relaxed_final.restart",
                "relaxed_final.restart")
            extension = replace_once(extension, r"^run\s+10000$", "run            15000")
            (case / "in.extensional").write_text(extension)
            relax_submit = (SOURCE / "submit_full.slurm").read_text()
            relax_submit = relax_submit.replace("cg4-32-relax", f"cg4-{name}")
            (case / "submit_relax.slurm").write_text(relax_submit)
            ext_submit = (EXT_SOURCE / "submit.slurm").read_text()
            ext_submit = ext_submit.replace("cg4-ext-wi013", f"cg4-{name}-ext")
            ext_submit = ext_submit.replace("#SBATCH --time=00:30:00", "#SBATCH --time=00:45:00")
            ext_submit = ext_submit.replace("-in in.extensional", "-in in.extensional")
            (case / "submit_extension.slurm").write_text(ext_submit)

            protocol = f"""# {name}

- Architecture: {branch_count} branch points per chain, {arm_length} beads per side arm, {nbackbone} backbone beads.
- 32 chains × 192 beads, 500 K, target density 0.72 g/cm³. The box is recalculated for this architecture's terminal-bead count.
- Initial topology seed: {seed}. DPD and velocity seeds are unique per architecture and recorded in `in.full`.
- Relaxation uses the existing CG4 soft DPD preparation, amplitude ramp, and 10,000-provisional-reference-time full-table stage.
- Preserve `relaxed_final.restart` as the starting structure for later extension-rate comparisons.
- Extension uses the tested 5.0e-6 fs⁻¹ rate, 2,000-step baseline, and 15,000 flow steps for Hencky strain 1.5.
- 10 MPI ranks (10 CPU cores) per Slurm job. This matrix has one structure per architecture, not replicate uncertainty.
- Bead masses remain provisional; the pair-table force/energy warning and branch-point angle assumption remain unresolved.

Check structural stationarity before calling the relaxed restart equilibrated. Monitor temperature and shortest box lengths during extension.
"""
            (case / "protocol.md").write_text(protocol)
            rows.append(f"| {name} | {branch_count} | {arm_length} | {nbackbone} | see `branched.data` |")

    (ROOT / "README.md").write_text("\n".join(rows) + "\n")
    print(f"Prepared 8 cases in {RUNS}")


if __name__ == "__main__":
    main()
