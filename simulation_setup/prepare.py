from __future__ import print_function

import csv
import hashlib
import json
import os
import sys

DT = 10.0
MID = 1.48817572082e-6
SENTINELS = {'linear', 'aim1_b04_a24', 'aim2_b04_a24'}
TABLES = ('CG_CG.pot_new', 'pe4_bond_opls.txt', 'pe4_angle_opls.txt')


def fingerprint(path):
    with open(path, 'rb') as handle:
        return hashlib.sha256(handle.read()).hexdigest()


def force_field(root):
    return """special_bonds lj 0.0 1.0 1.0 angle yes dihedral yes
pair_style table spline 1000
pair_coeff 1 1 {p}/CG_CG.pot_new Nonbonded_AA 11.925
pair_coeff 1 2 {p}/CG_CG.pot_new Nonbonded_AA 11.925
pair_coeff 2 2 {p}/CG_CG.pot_new Nonbonded_AA 11.925
bond_style table spline 2500
bond_coeff 1 {p}/pe4_bond_opls.txt Bonded_b1
angle_style table spline 9000
angle_coeff 1 {p}/pe4_angle_opls.txt Angle_ang
""".format(p=root)


def converters(source):
    return ("""units real
atom_style molecular
read_restart ../../source/{restart}
{force}
write_data start.data nocoeff
""".format(restart=source, force=force_field('../../source_tables')))


def flow_input(row):
    prep = ''
    if row['chains'] == 256 or row.get('matched_preparation'):
        prep = """velocity all create 500.0 {seed} mom yes rot yes dist gaussian
fix reeq all nvt temp 500.0 500.0 20000.0
dump prep all custom 1325000 reequil.*.lammpstrj id mol type x y z ix iy iz
dump_modify prep sort id first yes
thermo_style custom step temp press density
thermo_modify flush yes
run 2650000
undump prep
unfix reeq
""".format(seed=7511020 + int(row['topology_seed']))
    mode = row['mode']
    rate = row['rate_fs']
    flow_steps = int(round(row['target_hencky'] / (DT * rate)))
    frame_stride = flow_steps // (3 if mode == 'preflight' else 10)
    baseline_steps = 10000 if mode == 'preflight' else 100000
    return """units real
atom_style molecular
boundary p p p
read_data start.data nocoeff
{replicate}{force}
neighbor 2.0 bin
neigh_modify every 1 delay 0 check yes
comm_modify vel yes
timestep 10.0
thermo 1000
{prep}
reset_timestep 0
compute Tbase all temp
compute Pbase all pressure Tbase
thermo_style custom step c_Tbase c_Pbase[1] c_Pbase[2] c_Pbase[3] density
thermo_modify flush yes
fix base all nvt temp 500.0 500.0 20000.0
fix baseout all ave/time 100 1 100 c_Tbase c_Pbase[1] c_Pbase[2] c_Pbase[3] file baseline_stress.dat
run {baseline}
unfix baseout
unfix base
uncompute Pbase
uncompute Tbase

reset_timestep 0
change_box all triclinic
fix flow all nvt/uef temp 500.0 500.0 20000.0 erate {half:.15g} {half:.15g}
fix mom all momentum 100 linear 1 1 1
variable hencky equal step*dt*{rate:.15g}
variable rho equal density
variable bx equal lx
variable by equal ly
variable bz equal lz
variable tiltxy equal xy
variable tiltxz equal xz
variable tiltyz equal yz
thermo_style custom step c_flow_temp v_hencky c_flow_press[1] c_flow_press[2] c_flow_press[3] density lx ly lz xy xz yz
thermo_modify flush yes
fix flowout all ave/time 100 1 100 c_flow_temp c_flow_press[1] c_flow_press[2] c_flow_press[3] c_flow_press[4] c_flow_press[5] c_flow_press[6] v_hencky v_rho v_bx v_by v_bz v_tiltxy v_tiltxz v_tiltyz file flow_stress.dat
dump flowcfg all cfg/uef {frame_stride} flow.*.cfg mass type xs ys zs id mol
dump_modify flowcfg first yes
restart 100000 checkpoint.a checkpoint.b
run {steps}
write_restart final.restart
""".format(replicate='replicate 2 2 2\n' if row['chains'] == 256 else '',
           force=force_field('../../potentials'), prep=prep, baseline=baseline_steps,
           half=-rate/2.0, rate=rate, frame_stride=frame_stride, steps=flow_steps)


def stage_tables():
    os.mkdir('potentials')
    recorded = {}
    for name in TABLES:
        original = os.path.join('source_tables', name)
        dest = os.path.join('potentials', name)
        with open(original, 'rb') as handle:
            contents = handle.read()
        if name == 'CG_CG.pot_new':
            lines = contents.splitlines(True)
            found = [i for i, line in enumerate(lines) if line.split()[:2] == [b'N', b'239.000000']]
            if len(found) != 1:
                raise ValueError('Unexpected CG pair table header')
            i = found[0]
            lines[i] = lines[i].replace(b'239.000000', b'239', 1)
            contents = b''.join(lines)
        with open(dest, 'wb') as handle:
            handle.write(contents)
        recorded[name] = {'original': fingerprint(original), 'staged': fingerprint(dest)}
    return recorded


def make_entry(row, cell, mode, suffix='', rate=MID, strain=5.0, chains=32, round_number=6):
    case = row['run_id']
    key = mode + '-' + case.replace('cg4_shear_', '') + suffix
    source = 'extension%d_cases/%s/extension%d_final.restart' % (round_number, case, round_number)
    path = os.path.join('source', source)
    if not os.path.getsize(path):
        raise IOError('Empty restart at ' + path)
    return dict(key=key, source_restart=source, restart_sha256=fingerprint(path),
                restart_round=round_number, beads_per_chain=int(row['beads_per_chain']),
                chains=chains, cell=cell, replica=int(row['replica']), rate_fs=rate,
                mode=mode, topology_seed=int(row['topology_seed']), target_hencky=strain)


def write_cases(label, cases):
    for row in cases:
        mode_dir = os.path.join('runs', row['key'])
        if not os.path.isdir(mode_dir):
            os.makedirs(mode_dir)
        files = {'in.convert': converters(row['source_restart']), 'in.uef': flow_input(row)}
        for name, contents in files.items():
            path = os.path.join(mode_dir, name)
            if os.path.isfile(path):
                with open(path) as handle:
                    if handle.read() != contents:
                        raise ValueError('Conflicting staged input: ' + path)
            else:
                with open(path, 'w') as handle:
                    handle.write(contents)
    with open(label + '.cases', 'w') as handle:
        handle.writelines(row['key'] + '\n' for row in cases)


def stage_group(label, cases):
    write_cases(label, cases)
    path = label + '_manifest.json'
    with open(path + '.tmp', 'w') as handle:
        json.dump(cases, handle, indent=2, sort_keys=True)
    os.rename(path + '.tmp', path)


def stage_controls():
    with open('source_cases.csv') as handle:
        rows = {row['run_id']: row for row in csv.DictReader(handle)}
    controls = [
        make_entry(rows['cg4_shear_linear_r%02d' % replica], 'linear', 'controls',
                   '-earlier', round_number=5)
        for replica in (1, 2)
    ]
    matched = make_entry(rows['cg4_shear_aim1_b04_a24_r01'], 'aim1_b04_a24', 'controls',
                         '-matched-preparation')
    matched['matched_preparation'] = True
    controls.append(matched)
    stage_group('controls', controls)


def stage_trend():
    with open('extensional_comparison.json') as handle:
        comparison = json.load(handle)
    if len(comparison['runs']) != 27 or comparison['endpoint_hencky'] != [4.5, 5.0]:
        raise ValueError('Expected the completed 27-run baseline before adding intermediate counts')
    rate = comparison['scope']['rate_fs']
    with open('source_cases.csv') as handle:
        rows = list(csv.DictReader(handle))
    cases = []
    for row in rows:
        branches = int(row['branches'])
        if branches in (2, 3):
            cell = '%s_b%02d_a%02d' % (row['aim'], branches, int(row['arm_beads']))
            cases.append(make_entry(row, cell, 'trend', rate=rate))
    cells = {'%s_b%02d_a%02d' % (aim, branches, arm) for aim in ('aim1', 'aim2')
             for branches in (2, 3) for arm in (8, 24)}
    expected = {(cell, replica) for cell in cells for replica in (1, 2, 3)}
    if len(cases) != 24 or {(row['cell'], row['replica']) for row in cases} != expected:
        raise ValueError('Expected 24 intermediate-branch trajectories')
    stage_group('trend', cases)


def stage():
    with open('source_cases.csv') as handle:
        rows = list(csv.DictReader(handle))
    groups = {group: [] for group in ('preflight', 'midpoint', 'rate', 'earlier', 'size', 'production')}
    for row in rows:
        branches, arm = int(row['branches']), int(row['arm_beads'])
        if branches not in (0, 1, 4):
            continue
        cell = '%s_b%02d_a%02d' % (row['aim'], branches, arm) if branches else 'linear'
        if cell in SENTINELS:
            groups['midpoint'].append(make_entry(row, cell, 'midpoint'))
            if int(row['replica']) == 1:
                groups['rate'].append(make_entry(row, cell, 'rate', '-low', rate=5.0e-7))
                groups['rate'].append(make_entry(row, cell, 'rate', '-high', rate=5.0e-6))
                groups['size'].append(make_entry(row, cell, 'size', chains=256))
                if cell == 'aim2_b04_a24':
                    groups['preflight'].append(make_entry(row, cell, 'preflight', strain=0.15))
            if int(row['replica']) == 3:
                groups['earlier'].append(make_entry(row, cell, 'earlier', round_number=5))
        else:
            groups['production'].append(make_entry(row, cell, 'production'))
    actual = [len(groups[g]) for g in ('preflight', 'midpoint', 'rate', 'earlier', 'size', 'production')]
    if actual != [1, 9, 6, 3, 3, 18]:
        raise ValueError('Unexpected extensional manifest counts: ' + str(actual))

    table_hashes = stage_tables()
    for label, cases in groups.items():
        write_cases(label, cases)
    with open('manifest.json', 'w') as handle:
        json.dump(dict(groups=groups, tables=table_hashes), handle, indent=2, sort_keys=True)


if __name__ == '__main__':
    if sys.argv[1:] == ['controls']:
        stage_controls()
    elif sys.argv[1:] == ['trend']:
        stage_trend()
    else:
        stage()
