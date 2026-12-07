from __future__ import division, print_function

import json
import math
import os
import re
import sys

ATM_FS_TO_PA_S = 1.01325e-10
MAX_SENSITIVITY = 0.10


def read_json(path):
    with open(path) as handle:
        return json.load(handle)


def write_json(path, data):
    temp = '%s.tmp-%d' % (path, os.getpid())
    with open(temp, 'w') as handle:
        json.dump(data, handle, indent=2, sort_keys=True)
        handle.write('\n')
    os.rename(temp, path)


def numeric_table(path, fields):
    with open(path) as stream:
        values = [tuple(float(v) for v in line.split()) for line in stream
                  if line.strip() and not line.startswith('#')]
    if not values or any(len(row) != fields or
                         any(math.isnan(v) or math.isinf(v) for v in row) for row in values):
        raise ValueError('Invalid stress output: ' + path)
    return values


def average(values):
    if not values:
        raise ValueError('Missing samples for an averaging window')
    return sum(values) / len(values)


def mean_tension(rows):
    return average([0.5 * (x + y) - z for x, y, z in rows])


def face_height(box):
    lx, ly, lz, xy, xz, yz = box
    cross = math.sqrt((ly * lz)**2 + (xy * lz)**2 + (xy * yz - ly * xz)**2)
    return min(lz, ly * lz / math.hypot(lz, yz), lx * ly * lz / cross)


def collect(case):
    root = os.path.join('runs', case['key'])
    with open(os.path.join(root, 'log.uef')) as handle:
        log = handle.read()
    danger = re.findall(r'Dangerous builds\s*=\s*(\d+)', log)
    if 'ERROR' in log or not danger or any(int(value) for value in danger):
        raise ValueError('UEF run failed log or neighbor checks: ' + root)
    if not re.search(r'Loop time of .* on 16 procs', log):
        raise ValueError('UEF run did not use 16 MPI ranks: ' + root)
    if not os.path.getsize(os.path.join(root, 'final.restart')):
        raise ValueError('Missing final restart: ' + root)

    expected_atoms = case['chains'] * case['beads_per_chain']
    if not re.search(r'Loop time of .* with %d atoms' % expected_atoms, log):
        raise ValueError('Unexpected system size: ' + root)
    rows = numeric_table(os.path.join(root, 'flow_stress.dat'), 16)
    base = numeric_table(os.path.join(root, 'baseline_stress.dat'), 5)
    rate = case['rate_fs']
    target = case['target_hencky']
    if rows[0][0] not in (0, 100) or abs(rows[-1][8] - target) > 0.006:
        raise ValueError('Missing onset or endpoint of Hencky strain: ' + root)
    if any(b[0] - a[0] != 100 for a, b in zip(rows, rows[1:])):
        raise ValueError('Gap in flow data: ' + root)
    if any(abs(row[8] - row[0] * 10 * rate) > 0.00006 or abs(row[9] - 0.72) > 0.001
           for row in rows):
        raise ValueError('Hencky strain or density mismatch: ' + root)
    mean_temp = average([r[1] for r in rows])
    shortest_height = min(face_height(r[10:16]) for r in rows)
    if abs(mean_temp - 500) > 5 or shortest_height <= 23.85:
        raise ValueError('Temperature or periodic cell check failed: ' + root)

    chosen_base = base[len(base) // 5:]
    p0 = mean_tension([r[2:5] for r in chosen_base])

    def viscosity(start, stop):
        flow = mean_tension([r[2:5] for r in rows if start <= r[8] < stop])
        return dict(raw=flow * ATM_FS_TO_PA_S / rate,
                    corrected=(flow - p0) * ATM_FS_TO_PA_S / rate)

    report = dict(case, mean_temperature_K=mean_temp, hencky_last=rows[-1][8],
                  minimum_face_height_A=shortest_height, baseline_tensile_atm=p0)
    if case['mode'] == 'preflight':
        late = viscosity(0.10, 0.15)
        if late['corrected'] <= 0:
            raise ValueError('Expected positive tensile stress after flow onset')
        report['late'] = late
    else:
        report.update(early=viscosity(0.5, 1.0), penultimate=viscosity(4.0, 4.5),
                      late=viscosity(4.5, 5.0))
    return report


def compare(test, control):
    pairs = {}
    for window in ('early', 'late'):
        pairs[window] = {key: (test[window][key] - value) / abs(value)
                         for key, value in control[window].items() if value}
    passes = all(len(changes) == 2 and max(abs(change) for change in changes.values()) <= MAX_SENSITIVITY
                 for changes in pairs.values())
    return dict(cell=test['cell'], replica=test['replica'], test=test['mode'], relative_changes=pairs,
                within_screen=passes)


def read_results(cases):
    return [read_json(os.path.join('runs', row['key'], 'result.json')) for row in cases]


def release_fixed_size(groups, pilot):
    comparisons = pilot['comparisons']
    if len(comparisons) != 6 or not all(
        set(row['relative_changes']['late']) == {'raw', 'corrected'}
        and all(abs(value) <= MAX_SENSITIVITY for value in row['relative_changes']['late'].values())
        for row in comparisons
    ):
        raise ValueError('The late-window sensitivity check still holds the fixed-size comparison')
    design = groups['midpoint'] + groups['production']
    if len(design) != 27 or len(pilot['midpoint']) != 9 or any(
        row['chains'] != 32 or row['rate_fs'] != 1.48817572082e-6 or row['target_hencky'] != 5.0
        for row in design
    ):
        raise ValueError('Unexpected fixed-size design')
    early_flags = [dict(cell=row['cell'], test=row['test'], changes=row['relative_changes']['early'])
                   for row in comparisons if not row['within_screen']]
    write_json('fixed_size_release.json', dict(
        scope='32-chain finite-strain comparison', primary_hencky_window=[4.5, 5.0],
        rate_fs=design[0]['rate_fs'], expected_cases=len(design),
        late_sensitivity_cutoff=MAX_SENSITIVITY, startup_flags=early_flags,
        pilot_review='pilot_review.json'))
    print('Released the 32-chain finite-strain comparison; startup flags retained.')


def summarize_controls(pilot):
    rows = read_results(read_json('controls_manifest.json'))
    midpoint = {(row['cell'], row['replica']): row for row in pilot['midpoint']}
    linear = [row for row in pilot['earlier'] if row['cell'] == 'linear']
    linear.extend(row for row in rows if row['cell'] == 'linear')
    linear_comparisons = [compare(row, midpoint['linear', row['replica']]) for row in linear]
    matched = next(row for row in rows if row.get('matched_preparation'))
    large = next(row for row in pilot['size'] if row['cell'] == matched['cell'])
    reference = midpoint[matched['cell'], matched['replica']]
    write_json('startup_controls.json', dict(
        linear_earlier_vs_midpoint=linear_comparisons,
        aim1_preparation_at_32_chains=compare(matched, reference),
        aim1_size_with_matched_preparation=compare(large, matched), controls=rows))


def summarize_trend():
    comparison = read_json('extensional_comparison.json')
    added = read_results(read_json('trend_manifest.json'))
    rows = comparison['runs'] + added
    scope = dict(comparison['scope'], expected_cases=51, branched_counts=[1, 2, 3, 4])
    cells = {'linear'} | {'%s_b%02d_a%02d' % (aim, branches, arm)
                          for aim in ('aim1', 'aim2') for branches in (1, 2, 3, 4) for arm in (8, 24)}
    expected = {(cell, replica) for cell in cells for replica in (1, 2, 3)}
    if len(added) != 24 or len(rows) != 51 or {(row['cell'], row['replica']) for row in rows} != expected:
        raise ValueError('The extensional trend matrix is incomplete')
    if len({row['topology_seed'] for row in rows}) != 51 or any(
        row['chains'] != 32 or row['rate_fs'] != scope['rate_fs'] or row['target_hencky'] != 5.0
        for row in rows
    ):
        raise ValueError('Trend runs do not share the extensional protocol and independent starts')
    write_json('extensional_trends.json', dict(
        endpoint_hencky=comparison['endpoint_hencky'], scope=scope, runs=rows))
    print('Verified all 51 extensional comparison cases, including 24 intermediate-branch runs.')


def review(mode):
    if mode == 'trend-summary':
        summarize_trend()
        return
    groups = read_json('manifest.json')['groups']
    if mode in ('technical', 'case'):
        if mode == 'technical':
            row = groups['preflight'][0]
            output = 'preflight_pass.json'
        else:
            key = sys.argv[2]
            group = key.split('-', 1)[0]
            entries = (read_json(group + '_manifest.json') if group in ('controls', 'trend') else
                       [row for rows in groups.values() for row in rows])
            row = next(row for row in entries if row['key'] == key)
            output = os.path.join('runs', row['key'], 'result.json')
        write_json(output, collect(row))
        return
    if mode == 'pilot':
        selected = {label: read_results(groups[label]) for label in ('midpoint', 'rate', 'earlier', 'size')}
        midpoint = {(r['cell'], r['replica']): r for r in selected['midpoint']}
        comparisons = [compare(test, midpoint[test['cell'], test['replica']])
                       for label in ('earlier', 'size') for test in selected[label]]
        clear = all(row['within_screen'] for row in comparisons)
        write_json('pilot_review.json', dict(production_release=clear, comparisons=comparisons,
                                               **selected))
        print('Release provisional 32-chain matrix:', clear)
        return
    pilot = read_json('pilot_review.json')
    if mode == 'release-fixed-size':
        release_fixed_size(groups, pilot)
        return
    if mode == 'startup-controls':
        summarize_controls(pilot)
        return
    if mode == 'summary' and not pilot['production_release']:
        print('The crossed matrix is held. Review restart/size sensitivity.')
        return
    result = dict(endpoint_hencky=[4.5, 5.0], runs=pilot['midpoint'] + read_results(groups['production']))
    if mode == 'fixed-size-summary':
        result['scope'] = read_json('fixed_size_release.json')
        if len(result['runs']) != result['scope']['expected_cases']:
            raise ValueError('Incomplete fixed-size comparison')
    elif mode != 'summary':
        raise ValueError('Unknown review mode: ' + mode)
    write_json('extensional_comparison.json', result)


if __name__ == '__main__':
    review(sys.argv[1])
