from __future__ import print_function

import math
import os
import re
import subprocess
import sys

from campaign import BASELINE, EXTENSION_STEPS, RATE, atomic_json, decision, manifest

TABLES = '''bond_style table spline 2500
bond_coeff 1 ../../../potentials/pe4_bond_opls.txt Bonded_b1
angle_style table spline 9000
angle_coeff 1 ../../../potentials/pe4_angle_opls.txt Angle_ang
neighbor 2.0 bin
neigh_modify every 1 delay 0 check yes
comm_modify vel yes
timestep 10.0
thermo 1000
thermo_modify flush yes
'''

PRESSURE = ' '.join('c_Pflow[%d]' % i for i in range(1, 7))
BASE_PRESSURE = ' '.join('c_Pbase[%d]' % i for i in range(1, 7))


def step_count(strain, rate):
    return int(math.ceil(strain / (rate * 10.0)))


def force_field(dpd_seed):
    coeffs = []
    if dpd_seed is None:
        style = 'table spline 1000'
        table_style = ''
    else:
        style = 'hybrid/overlay table spline 1000 dpd/tstat 500.0 500.0 5.625 %d' % dpd_seed
        table_style = 'table '
    for pair in ('1 1', '1 2', '2 2'):
        coeffs.append('pair_coeff %s %s../../../potentials/CG_CG.pot_new Nonbonded_AA 11.925' %
                      (pair, table_style))
        if dpd_seed is not None:
            coeffs.append('pair_coeff %s dpd/tstat 292.02013677 5.625' % pair)
    return 'pair_style ' + style + '\n' + '\n'.join(coeffs) + '\n' + TABLES


def make_input(restart, rate, origin, steps, baseline, resume=False, dpd_seed=None):
    lines = ['units real', 'atom_style molecular', 'read_restart ' + restart,
             'special_bonds lj 0.0 1.0 1.0 angle yes dihedral yes', force_field(dpd_seed)]
    if dpd_seed is not None:
        lines.extend([
            'fix integ all nve',
            'thermo_style custom step temp etotal press density pxx pyy pzz pxy lx ly lz',
            'thermo_modify flush yes',
        ])
    elif not resume:
        lines.extend([
            'compute Tbase all temp', 'compute Pbase all pressure Tbase',
            'thermo_style custom step c_Tbase c_Pbase[4] density',
            'thermo_modify flush yes',
            'fix base all nvt temp 500.0 500.0 20000.0',
            'fix baseout all ave/time 100 1 100 c_Tbase %s file baseline.dat' % BASE_PRESSURE,
            'run %d' % baseline,
            'unfix baseout', 'unfix base', 'uncompute Pbase', 'uncompute Tbase',
            'change_box all triclinic',
        ])

    if dpd_seed is None:
        lines.extend([
            'fix deform all deform 1 xy erate %.15g remap v units box flip yes' % rate,
            'fix flow all nvt/sllod temp 500.0 500.0 20000.0',
            'fix mom all momentum 100 linear 1 1 1',
            'compute Pflow all pressure flow_temp',
            'variable gamma equal (step-%d)*%.15g*10.0' % (origin, rate),
            'variable rho equal density', 'variable bx equal lx',
            'variable by equal ly', 'variable tilt equal xy',
            'thermo_style custom step c_flow_temp %s density lx ly lz xy v_gamma' % PRESSURE,
            'thermo_modify flush yes',
            'fix flowout all ave/time 100 1 100 c_flow_temp %s v_rho v_bx v_by v_tilt v_gamma file flow.dat'
            % PRESSURE,
        ])

    lines.extend([
        'restart 100000 checkpoint.a checkpoint.b',
        'dump traj all custom 50000 structure.lammpstrj id mol type x y z ix iy iz',
        'dump_modify traj sort id',
        'run %d' % steps,
        'write_restart final.restart',
    ])
    return '\n'.join(lines) + '\n'


def run_simulation(key, phase, exe, input_text, metadata):
    work = os.path.join('runs', key, phase)
    os.makedirs(work)
    with open(os.path.join(work, 'in.run'), 'w') as handle:
        handle.write(input_text)
    invoke = ['srun', '--mpi=pmix_v2', '--export=ALL', '--ntasks=16',
              '--ntasks-per-node=16', '--cpus-per-task=1', '--cpu-bind=cores', exe,
              '-in', 'in.run', '-log', 'log.lammps', '-screen', 'screen.lammps']
    subprocess.check_call(invoke, cwd=work)
    with open(os.path.join(work, 'log.lammps')) as handle:
        log = handle.read()
    danger = re.findall(r'Dangerous builds\s*=\s*(\d+)', log)
    if 'ERROR:' in log or not danger or any(int(value) for value in danger):
        raise RuntimeError('LAMMPS error or neighbor-build check failed: ' + work)
    if not os.path.getsize(os.path.join(work, 'final.restart')):
        raise RuntimeError('Missing final restart in ' + work)
    atomic_json(os.path.join(work, 'completed.json'), metadata)


def start(row, exe, strain, phase, baseline=BASELINE, steps=None, resume_steps=0):
    round_number = int(row['restart_round'])
    restart = '../../../source/extension%d_cases/%s/extension%d_final.restart' % (
        round_number, row['run_id'], round_number)
    origin = EXTENSION_STEPS[round_number] + baseline
    rate = float(row['rate_fs'])
    if resume_steps:
        restart = '../20/final.restart'
    if steps is None:
        steps = step_count(strain, rate) - resume_steps
    input_text = make_input(restart, rate, origin, steps, baseline, bool(resume_steps))
    metadata = {'origin': origin, 'end_step': origin + steps + resume_steps,
                'rate_fs': rate, 'strain': strain, 'baseline_steps': baseline}
    run_simulation(row['key'], phase, exe, input_text, metadata)


def preflight(exe):
    row = next(r.copy() for r in manifest('pilot') if
               r['run_id'] == 'cg4_shear_aim2_b04_a24_r01')
    row['key'] = 'preflight'
    start(row, exe, 0, '20', baseline=10000, steps=50000)
    start(row, exe, 0, 'resume', baseline=10000, steps=10000, resume_steps=50000)
    start(row, exe, 0, 'continuous', baseline=10000, steps=60000)
    from campaign import flow_records, require_preflight
    require_preflight(*[flow_records('preflight', phase) for phase in ('20', 'resume', 'continuous')])
    atomic_json('preflight_pass.json', {'mpi_ranks': 16, 'test_case': row['run_id']})


def diagnostic(row, exe, ns):
    run_id = row['run_id']
    restart = '../../../source/extension6_cases/%s/extension6_final.restart' % run_id
    steps = int(math.ceil(ns * 100000))
    seed = 7510000 + int(row['seed'])
    input_text = make_input(restart, RATE, 0, steps, 0, dpd_seed=seed)
    run_simulation('diagnostic-' + run_id, 'no_flow', exe, input_text,
                   {'duration_ns': ns, 'end_step': EXTENSION_STEPS[6] + steps})


def main(mode, index, exe):
    if mode == 'preflight':
        preflight(exe)
        return
    if mode in ('diagnostic', 'production'):
        review = decision('decision_final.json')
        if mode == 'diagnostic':
            row = manifest('pilot')[index]
            if row['cell'] in review['sensitive']:
                diagnostic(row, exe, review['diagnostic_ns'][row['cell']])
            else:
                print('No additional relaxation selected for ' + row['run_id'])
        elif review['mode'] == 'hold':
            print('Production deferred after a material start-state shift.')
        else:
            row = manifest('production')[index]
            start(row, exe, review['horizon'], str(review['horizon']))
    elif mode == 'continue':
        if decision('decision20.json')['horizon'] == 40:
            row = manifest('primary')[index]
            start(row, exe, 40, '40', resume_steps=step_count(20, float(row['rate_fs'])))
        else:
            print('Strain 20 met the pilot criterion.')
    else:
        row = manifest(mode)[index]
        start(row, exe, 20, '20')


if __name__ == '__main__':
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3])
