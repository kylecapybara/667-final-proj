#!/usr/bin/env python3
"""Render CG4 inputs using the sequence of Sliozberg-Andzelm (2012)."""

from pathlib import Path
import math

MASS = 56.108  # g/mol, provisional interior-bead mass
TEMPERATURE = 500.0  # K
KB = 0.00198720425864083  # kcal/(mol K)
MASS_ENERGY_CONVERSION = 2390.057361  # real-unit m*v^2 to kcal/mol
GAMMA_CONVERSION = 0.0004184  # g/(mol fs) per (kcal/mol fs/A^2)
DPD_FRICTION_REDUCED = 4.5
DPD_CUTOFF = 5.625  # A, CG4 tabulated nonbonded minimum / repulsive-core scale
DPD_A_START_KBT = 25.0
DPD_A_STOP_KBT = 100.0  # match finite CG4 table core, rather than KG's unbounded WCA
TABLE_CUTOFF = 11.925
TABLE_WELL_DEPTH = 0.604014  # kcal/mol; magnitude of minimum in supplied table
TABLE_WELL_POSITION = 5.625  # A
DT = 20.0  # fs
STAGE2_TAU_DPD = 500.0
STAGE3_TAU_DPD = 5.5
STAGE4_TAU_CG = 10000.0
N_RAMP_SEGMENTS = 20
DPD_SEED = 6677401
PREFLIGHT_SEED = 6677402
VELOCITY_SEED = 6677403


def main():
    kbt = KB * TEMPERATURE
    tau_cg = DPD_CUTOFF * math.sqrt(MASS_ENERGY_CONVERSION * MASS / kbt)
    tau_dpd = math.sqrt(DPD_FRICTION_REDUCED) * tau_cg
    tau_lj = TABLE_WELL_POSITION * math.sqrt(
        MASS_ENERGY_CONVERSION * MASS / TABLE_WELL_DEPTH)
    gamma_phys = DPD_FRICTION_REDUCED * MASS / tau_cg
    gamma_lmp = gamma_phys / GAMMA_CONVERSION
    a_start = DPD_A_START_KBT * kbt / DPD_CUTOFF
    a_stop = DPD_A_STOP_KBT * kbt / DPD_CUTOFF
    n_stage2 = round(STAGE2_TAU_DPD * tau_dpd / DT)
    n_stage3 = round(STAGE3_TAU_DPD * tau_dpd / DT)
    n_stage4 = round(STAGE4_TAU_CG * tau_lj / DT)
    base, extra = divmod(n_stage3, N_RAMP_SEGMENTS)

    common = f"""# CG4 sparse-short comb, 32 chains
units          real
dimension      3
boundary       p p p
atom_style     molecular
read_data      branched.data

special_bonds  lj 0.0 1.0 1.0 angle yes dihedral yes
neighbor       2.0 bin
neigh_modify   every 1 delay 0 check yes
comm_modify    vel yes

bond_style     table spline 2500
bond_coeff     1 ../../potentials/pe4_bond_opls.txt Bonded_b1
angle_style    table spline 9000
angle_coeff    1 ../../potentials/pe4_angle_opls.txt Angle_ang

timestep       {DT:.1f}
velocity       all create {TEMPERATURE:.1f} {VELOCITY_SEED} mom yes rot yes dist gaussian
fix            integ all nve
thermo         1000
thermo_style   custom step temp pe ke etotal press density pxx pyy pzz cpu
thermo_modify  flush yes
dump           trj all custom 10000 dump.relax.lammpstrj id mol type x y z ix iy iz
dump_modify    trj sort id
restart        100000 restart.*.bin

# Reduced-unit mapping used for the DPD stages:
# kBT={kbt:.8f} kcal/mol; rc={DPD_CUTOFF:.3f} A; m={MASS:.3f} g/mol;
# tau_DPD={tau_dpd:.3f} fs; gamma={gamma_lmp:.6f} in real-unit force/velocity units.
# The final DPD amplitude matches the finite tabulated CG4 repulsive core.
pair_style     dpd {TEMPERATURE:.1f} {DPD_CUTOFF:.3f} {DPD_SEED}
"""

    coeff_lines = lambda amplitude: "\n".join(
        f"pair_coeff     {i} {j} {amplitude:.8f} {gamma_lmp:.8f} {DPD_CUTOFF:.3f}"
        for i, j in ((1, 1), (1, 2), (2, 2)))
    full_pair = f"""pair_style     hybrid/overlay table spline 1000 dpd/tstat {TEMPERATURE:.1f} {TEMPERATURE:.1f} {DPD_CUTOFF:.3f} {DPD_SEED + 1}
pair_coeff     1 1 table ../../potentials/CG_CG.pot_new Nonbonded_AA {TABLE_CUTOFF:.3f}
pair_coeff     1 2 table ../../potentials/CG_CG.pot_new Nonbonded_AA {TABLE_CUTOFF:.3f}
pair_coeff     2 2 table ../../potentials/CG_CG.pot_new Nonbonded_AA {TABLE_CUTOFF:.3f}
pair_coeff     1 1 dpd/tstat {gamma_lmp:.8f} {DPD_CUTOFF:.3f}
pair_coeff     1 2 dpd/tstat {gamma_lmp:.8f} {DPD_CUTOFF:.3f}
pair_coeff     2 2 dpd/tstat {gamma_lmp:.8f} {DPD_CUTOFF:.3f}
"""

    preflight = common + f"""
print "Preflight: 100 DPD steps at low amplitude"
{coeff_lines(a_start)}
run            100

print "Preflight: 100 full-table plus DPD-thermostat steps"
{full_pair}
run            100
write_data     preflight_final.data
write_restart  preflight_final.restart
"""
    Path("in.preflight").write_text(preflight)

    full = common + f"""
print "Stage 2: soft DPD equilibration for {STAGE2_TAU_DPD:g} tau_DPD"
{coeff_lines(a_start)}
run            {n_stage2}
write_data     after_dpd.data
write_restart  after_dpd.restart

print "Stage 3: ramp DPD amplitude from {DPD_A_START_KBT:g} to {DPD_A_STOP_KBT:g} kBT/rc over {STAGE3_TAU_DPD:g} tau_DPD"
"""
    for i in range(1, N_RAMP_SEGMENTS + 1):
        amplitude = a_start + (a_stop - a_start) * i / N_RAMP_SEGMENTS
        nsteps = base + (1 if i <= extra else 0)
        full += coeff_lines(amplitude) + f"\nrun            {nsteps}\n"
    full += f"""
write_data     after_push.data
write_restart  after_push.restart

print "Stage 4: full CG4 tabulated interaction plus DPD thermostat for {STAGE4_TAU_CG:g} tau_CG"
{full_pair}
run            0
run            {n_stage4}
write_data     relaxed_final.data
write_restart  relaxed_final.restart
"""
    Path("in.full").write_text(full)

    summary = f"""# Sliozberg–Andzelm protocol adaptation for CG4

This run follows the paper's sequence: phantom chains with target large-scale dimensions, DPD soft-potential equilibration, a fast repulsion ramp, then the target pair potential with a DPD thermostat. The paper's numeric parameters were for a Kremer–Grest model. This input maps its reduced time scales to the CG4 mass, temperature, and length/energy scales, and matches the soft-potential ceiling to the finite CG4 table core.

## Derived values

- Target: {TEMPERATURE:.0f} K, density 0.72 g/cm³, {DT:.0f} fs timestep.
- DPD range: {DPD_CUTOFF:.3f} Å, selected from the supplied CG4 table's repulsive-core/well scale.
- kBT: {kbt:.6f} kcal/mol.
- tau_CG: {tau_cg:.3f} fs; tau_DPD: {tau_dpd:.3f} fs using sqrt(c) tau_CG with c={DPD_FRICTION_REDUCED:g}.
- DPD friction: {gamma_lmp:.6f} in `units real` force/velocity units, converted from c={DPD_FRICTION_REDUCED:g}.
- Stage 2: {n_stage2:,} steps ({n_stage2 * DT / 1e6:.3f} ns), corresponding to {STAGE2_TAU_DPD:g} tau_DPD. Initial A={a_start:.6f} kcal/(mol Å), 25 kBT/rc.
- Stage 3: {n_stage3:,} steps ({n_stage3 * DT / 1e6:.4f} ns), ramped in {N_RAMP_SEGMENTS} coefficient updates to A={a_stop:.6f} kcal/(mol Å), 100 kBT/rc. This gives a soft-potential maximum near the table's finite repulsive-core energy (about 49.5 kcal/mol). The paper used 1000 kBT for its unbounded KG WCA core; that value is not copied here.
- Stage 4: sigma_CG={TABLE_WELL_POSITION:.3f} Å and epsilon_CG={TABLE_WELL_DEPTH:.6f} kcal/mol from the tabulated well position and depth define a characteristic tau_CG-LJ={tau_lj:.3f} fs. The 10,000-tau target is {n_stage4:,} steps ({n_stage4 * DT / 1e6:.3f} ns). This is a CG4 reference time, not an experimental time mapping.
- The final stage runs the full supplied table through {TABLE_CUTOFF:.3f} Å, with a 500 K DPD thermostat and fixed volume.

## Interpretation

The stage sequence and structural checks follow Sliozberg and Andzelm, *Chemical Physics Letters* 523 (2012), 139–143 ([DOI](https://doi.org/10.1016/j.cplett.2011.12.040)). The `in.full` input uses DPD as a pairwise thermostat during the entire protocol. The 100 kBT/rc ceiling is a CG4-specific finite-core match, not a value reported by the paper. Stage 4 duration uses the CG4 table's well position and depth as a reference scale. Neither mapping should be treated as a measured physical time mapping.

Inspect stationarity of temperature, energy, pressure, bond/angle distributions, RDF, internal distances, and chain dimensions before calling the melt equilibrated. One 32-chain configuration is still only one replica.
"""
    Path("protocol_parameters.md").write_text(summary)
    print(f"tau_CG={tau_cg:.3f} fs; tau_DPD={tau_dpd:.3f} fs; gamma={gamma_lmp:.6f}")
    print(f"steps: stage2={n_stage2}, stage3={n_stage3}, stage4={n_stage4}")


if __name__ == "__main__":
    main()
