from __future__ import division, print_function

import csv
import json
import math
import os
import sys

RATE = 1.48817572082e-6
BASELINE = 100000
EXTENSION_STEPS = {round_number: 1436011 + round_number * 2650426 for round_number in (5, 6)}
PILOT_CELLS = ('linear', 'aim1_b04_a24', 'aim2_b04_a24')
DRIFT_TOL = 0.05
START_TOL = 0.10
ATM_FS_TO_PA_S = 1.01325e-10


def atomic_json(path, data):
    temp = '%s.tmp-%d' % (path, os.getpid())
    with open(temp, 'w') as handle:
        json.dump(data, handle, indent=2, sort_keys=True)
        handle.write('\n')
    os.rename(temp, path)


def decision(path):
    with open(path) as handle:
        return json.load(handle)


def manifest(group):
    return decision('manifest.json')[group]


def cell_for(row):
    if row['aim'] == 'shared_linear_control':
        return 'linear'
    return '%s_b%02d_a%02d' % (row['aim'], int(row['branches']), int(row['arm_beads']))


def stage():
    import hashlib
    with open('case_table.csv') as handle:
        rows = list(csv.DictReader(handle))
    groups = {group: [] for group in ('pilot', 'paired', 'half', 'production')}
    for row in rows:
        branches = int(row['branches'])
        if branches not in (0, 1, 4):
            continue
        cell = cell_for(row)
        seed = int(row['replica'])
        entry = dict(cell=cell, seed=seed, topology_seed=int(row['topology_seed']),
                     run_id=row['run_id'], restart_round=6, key=row['run_id'], rate_fs=RATE)
        if cell in PILOT_CELLS:
            groups['pilot'].append(entry)
            if seed == 3:
                groups['paired'].append(dict(entry, restart_round=5, key='from_ext5-' + entry['key']))
            if cell != 'aim1_b04_a24':
                groups['half'].append(dict(entry, rate_fs=RATE / 2, key='half_rate-' + entry['key']))
        else:
            groups['production'].append(entry)
    if [len(groups[group]) for group in ('pilot', 'paired', 'half', 'production')] != [9, 3, 6, 18]:
        raise ValueError('Unexpected manifest counts')
    fingerprints = {}
    for group in groups.values():
        for row in group:
            ext = row['restart_round']
            path = 'source/extension%d_cases/%s/extension%d_final.restart' % (ext, row['run_id'], ext)
            if path not in fingerprints:
                with open(path, 'rb') as handle:
                    payload = handle.read()
                if not payload:
                    raise IOError('Empty restart: ' + path)
                fingerprints[path] = hashlib.sha256(payload).hexdigest()
            row['restart_sha256'] = fingerprints[path]
    tables = {}
    for name in ('CG_CG.pot_new', 'pe4_bond_opls.txt', 'pe4_angle_opls.txt'):
        with open(os.path.join('potentials', name), 'rb') as handle:
            tables[name] = hashlib.sha256(handle.read()).hexdigest()
    groups['primary'] = groups['pilot'] + groups['paired']
    groups['table_sha256'] = tables
    atomic_json('manifest.json', groups)
    print('Validated 27 extension-6 restarts, three extension-5 restarts, and three potential tables.')


def avg(values):
    return sum(values) / len(values)


def sample_sd(values):
    mid = avg(values)
    return math.sqrt(sum((value - mid) ** 2 for value in values) / (len(values) - 1))


def statistical_inefficiency(values):
    if len(values) < 4:
        return 1.0
    center = avg(values)
    residuals = [value - center for value in values]
    n = len(residuals)
    variance = sum(x * x for x in residuals) / n
    if not variance:
        return 1.0
    total = 0.0
    previous = float('inf')
    for lag in range(1, min(n // 4, 2000), 2):
        pair = sum(sum(a * b for a, b in zip(residuals, residuals[offset:])) / (n * variance)
                   for offset in (lag, lag + 1))
        if pair <= 0:
            break
        previous = min(pair, previous)
        total += previous
    return 1.0 + 2.0 * total


def stats(values):
    mean = avg(values)
    g = statistical_inefficiency(values)
    size = max(100, int(math.ceil(2 * g)))
    blocks = [avg(values[i:i + size]) for i in range(0, len(values) - size + 1, size)]
    if len(blocks) < 5:
        return mean, None, len(blocks)
    return mean, sample_sd(blocks) / math.sqrt(len(blocks)), len(blocks)


def numeric_file(path, ncol):
    rows = []
    with open(path) as handle:
        for line in handle:
            parts = line.split()
            if parts and not parts[0].startswith('#'):
                if len(parts) != ncol:
                    raise ValueError('Unexpected columns in ' + path)
                row = tuple(float(value) for value in parts)
                if any(math.isnan(value) or math.isinf(value) for value in row):
                    raise ValueError('Nonfinite data in ' + path)
                rows.append(row)
    if not rows:
        raise ValueError('No data in ' + path)
    return rows


def flow_records(key, phase):
    work = os.path.join('runs', key, str(phase))
    info = decision(os.path.join(work, 'completed.json'))
    rows = numeric_file(os.path.join(work, 'flow.dat'), 13)
    start = info['origin']
    rate = info['rate_fs']
    end = info['end_step']
    if end - rows[-1][0] >= 100 or rows[-1][0] > end:
        raise ValueError('Incomplete flow time series in ' + work)
    if abs(avg([r[1] for r in rows]) - 500) > 5:
        raise ValueError('Flow temperature outside 500 +/- 5 K in ' + work)
    for i, r in enumerate(rows):
        step, rho, lx, ly, tilt, gamma = r[0], r[8], r[9], r[10], r[11], r[12]
        if i and step != rows[i - 1][0] + 100:
            raise ValueError('Flow sample gap or duplication in ' + work)
        expected = (step - start) * rate * 10
        modulo = (tilt - expected * ly) / lx
        if abs(gamma - expected) > 0.00011 or abs(modulo - round(modulo)) * lx / ly > 0.00015:
            raise ValueError('Strain history is inconsistent with the box in %s, step %d' % (work, step))
        if abs(rho - 0.72) > 0.001 or min(lx / math.sqrt(1.0 + (tilt / ly) ** 2), ly) <= 23.85:
            raise ValueError('Density or periodic cutoff check failed in ' + work)
    return rows


def require_preflight(first, resumed, continuous):
    if not any(abs(a[11] - b[11]) > a[9] / 2 for a, b in zip(first, first[1:])):
        raise ValueError('The preflight did not reach a box flip')
    if resumed[0][0] - first[-1][0] != 100:
        raise ValueError('Checkpoint introduced a time gap')
    split = first + resumed
    if [r[0] for r in split] != [r[0] for r in continuous]:
        raise ValueError('Checkpoint and continuous runs used inconsistent steps')
    mean_resumed = avg([r[1] for r in resumed])
    mean_continuous = avg([r[1] for r in continuous[-len(resumed):]])
    if abs(mean_resumed - mean_continuous) > 4:
        raise ValueError('Checkpoint and continuous runs disagree on flow temperature')
    pressure_change = avg([r[5] for r in resumed]) - avg([r[5] for r in continuous[-len(resumed):]])
    print('Checkpoint minus continuous mean Pxy in shared segment: %.4g atm' % pressure_change)


def baseline_stats(key, phase):
    work = os.path.join('runs', key, str(phase))
    base = numeric_file(os.path.join(work, 'baseline.dat'), 8)
    origin = decision(os.path.join(work, 'completed.json'))['origin']
    if origin - base[-1][0] >= 100 or base[-1][0] > origin:
        raise ValueError('Baseline ended at an unexpected step in ' + work)
    return stats([row[5] for row in base if row[0] >= origin - BASELINE * 0.8])[:2]


def startup_peak(records, baseline, rate):
    bins = {}
    for row in records:
        if 0 <= row[12] < 10:
            bins.setdefault(int(row[12] / 0.25), []).append(-row[5])
    winner = max(sorted(bins), key=lambda index: avg(bins[index]))
    return (winner + 0.5) * 0.25, (avg(bins[winner]) + baseline) * ATM_FS_TO_PA_S / rate


def metrics(row, horizon, continued=False):
    key = row['key']
    flow_phase = str(horizon)
    base_phase = '20' if continued else flow_phase
    baseline, baseline_se = baseline_stats(key, base_phase)
    records = flow_records(key, flow_phase)
    if continued:
        primary = flow_records(key, '20')
        if records[0][0] - primary[-1][0] != 100:
            raise ValueError('Missing or duplicated samples at the checkpoint for ' + key)
    else:
        primary = records
    early, split = horizon * 0.6, horizon * 0.8
    pre, pre_se, pre_blocks = stats([-r[5] for r in records if early <= r[12] < split])
    late, late_se, late_blocks = stats([-r[5] for r in records if split <= r[12] < horizon])
    adjusted = late + baseline
    drift = (late - pre) / abs(adjusted) if adjusted else None
    # Five blocks per window gives a conservative 95% multiplier of 2.776.
    drift_half_width = None
    if pre_se is not None and late_se is not None and adjusted:
        drift_half_width = 2.776 * math.hypot(pre_se, late_se) / abs(adjusted)
    rate = row['rate_fs']
    peak_strain, peak_eta = startup_peak(primary, baseline, rate)
    return {
        'run_id': row['run_id'], 'cell': row['cell'], 'seed': row['seed'],
        'late_raw_stress_atm': late, 'late_raw_stress_se_atm': late_se,
        'baseline_pxy_atm': baseline, 'baseline_se_atm': baseline_se,
        'late_stress_atm': adjusted, 'eta_Pa_s': adjusted * ATM_FS_TO_PA_S / rate,
        'eta_raw_Pa_s': late * ATM_FS_TO_PA_S / rate,
        'startup_peak_strain': peak_strain, 'startup_peak_eta_Pa_s': peak_eta,
        'N1_Pa': avg([(r[3] - r[2]) * 101325 for r in records if split <= r[12] < horizon]),
        'N2_Pa': avg([(r[4] - r[3]) * 101325 for r in records if split <= r[12] < horizon]),
        'late_mean_temperature_K': avg([r[1] for r in records if split <= r[12] < horizon]),
        'drift': drift, 'drift_95_half_width': drift_half_width,
        'early_blocks': pre_blocks, 'late_blocks': late_blocks,
        'plateau': drift is not None and drift_half_width is not None and
        abs(drift) + drift_half_width <= DRIFT_TOL and adjusted > 0,
    }


def review_pilot(horizon):
    continued = horizon == 40
    main = [metrics(row, horizon, continued) for row in manifest('pilot')]
    extra = [metrics(row, horizon, continued) for row in manifest('paired')]
    pairs = []
    for earlier in extra:
        later = next(item for item in main if item['run_id'] == earlier['run_id'])
        delta = earlier['late_stress_atm'] - later['late_stress_atm']
        scale = abs(later['late_stress_atm'])
        terms = [item[key] for item in (earlier, later)
                 for key in ('late_raw_stress_se_atm', 'baseline_se_atm')]
        half_width = None if None in terms or not scale else 2.776 * math.sqrt(sum(x * x for x in terms)) / scale
        relative = delta / scale if scale else None
        material = relative is not None and half_width is not None and abs(relative) - half_width > START_TOL
        equivalent = relative is not None and half_width is not None and abs(relative) + half_width <= START_TOL
        pairs.append(dict(cell=later['cell'], run_id=later['run_id'], relative_change=relative,
                          half_width=half_width, material=material, equivalent=equivalent))
    stable = all(item['plateau'] for item in main) and all(pair['equivalent'] for pair in pairs)
    sensitive = [pair['cell'] for pair in pairs if pair['material']]
    atomic_json('pilot%d.json' % horizon, dict(pilot=main, comparisons=pairs, paired=extra))
    return stable, sensitive


def review(mode):
    if mode == 'review20':
        stable, sensitive = review_pilot(20)
        atomic_json('decision20.json', dict(horizon=20 if stable else 40))
    elif mode == 'review_final':
        horizon = decision('decision20.json')['horizon']
        stable, sensitive = review_pilot(horizon)
        production = 'hold' if sensitive else 'steady_candidate' if stable else 'finite_strain'
        atomic_json('decision_final.json', dict(horizon=horizon, sensitive=sensitive, mode=production,
                                              diagnostic_ns=decision('diagnostic_horizons.json')))
        print('Production protocol: %s, strain %d' % (production, horizon))
    elif mode == 'review_rates':
        fast = [metrics(row, 20) for row in manifest('pilot') if row['cell'] != 'aim1_b04_a24']
        half = [metrics(row, 20) for row in manifest('half')]
        atomic_json('rate_comparison.json', dict(original=fast, half_rate=half))
    elif mode == 'review_production':
        final = decision('decision_final.json')
        if final['mode'] == 'hold':
            print('Production was held. See decision_final.json.')
            return
        horizon = final['horizon']
        out = [metrics(row, horizon, horizon == 40) for row in manifest('pilot')]
        out += [metrics(row, horizon) for row in manifest('production')]
        cells = {}
        for key in sorted(set(row['cell'] for row in out)):
            selected = [row for row in out if row['cell'] == key]
            values = [row['eta_Pa_s'] for row in selected]
            cells[key] = dict(n=len(values), mean=avg(values), sd=sample_sd(values),
                              all_plateau=all(row['plateau'] for row in selected))
        atomic_json('production_summary.json', dict(runs=out, cells=cells, protocol=final))


if __name__ == '__main__':
    if sys.argv[1] == 'stage':
        stage()
    else:
        review(sys.argv[1])
