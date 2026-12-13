"""Revalidate every run and compare only complete, predeclared blocks."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

import numpy as np
import run
import quality
from extras import SPECS

SCOPES = {('fixed', 'on'): 'redistribution', ('native', 'on'): 'whole_path',
          ('native', 'fixed'): 'fixed_path'}
BOUNDARIES = ('event_ms', 'kernel_ms')
PHASES = ('forward', 'backward', 'complete')
IDENTITY = ('case', 'commit', 'nodes', 'cap', 'route', 'reference', 'image', 'protocol',
            'wheel', 'source_tree', 'dw_rtol', 'reverse_pair', 'config')
GROUP = IDENTITY + ('baseline', 'candidate', 'scope', 'boundary', 'phase')
WEIGHTS = {'extra_' + r['alias']: (r['weight'], r['sha']) for r in SPECS if r['weight']}


def read(path):
    return json.loads(path.read_bytes())


def validated(directory, job):
    lock = read(directory / 'source_lock.json')
    raw = (directory / 'report.json').read_bytes()
    report = json.loads(raw)
    summary = run.summarize(raw, job)
    assert summary == read(directory / 'summary.json'), 'summary mismatch'
    if (directory / 'runtime.json').is_file():
        runtime = read(directory / 'runtime.json')
        assert runtime['wheel_sha256'] == summary['wheel_sha256'], 'runtime wheel mismatch'
        assert runtime['commit'] == job['commit'] and runtime['tree'] == lock['candidate']['source_tree']
    assert report['source_provenance'] == dict(lock['candidate'], commit=lock['commit'])
    assert lock['capacity'] == job['cap']
    assert lock['route'] == 'routes/' + job['case'] + '.npy'
    assert lock['meta'] == 'meta/' + job['case'] + '.npz'
    for field in ('meta', 'route'):
        assert lock['inputs'][lock[field]] == job[field + '_sha256']
    trial = job.get('trial', {})
    if trial:
        assert lock['trial'] == trial and lock['protocol'] == job['protocol'] and lock['mode'] == job['mode']
        assert trial['started_ns'] > 0
        run.trial_options(trial['block_id'], ','.join(trial['order']) or None, job['mode'],
                          trial['dw_rtol'], trial['reverse_pair'], job['frames'])
    # Include even unrecognised upstream configuration flags in matching.
    config = {k: v for k, v in report['config'].items()
              if k not in ('flexbal', 'flexbal_fixed_owner', 'compare_fixed_dw', 'flexbal_proportional', 'routes')}
    ident = dict(case=job['case'], commit=job['commit'], nodes='-'.join(map(str, job['nodes'])),
                 cap=job['cap'], route=job['route_sha256'], reference=job['meta_sha256'],
                 image=job['image'], protocol=job['protocol'], wheel=summary['wheel_sha256'],
                 source_tree=lock['candidate']['source_tree'], dw_rtol=trial.get('dw_rtol'),
                 reverse_pair=trial.get('reverse_pair'), config=run.digest(json.dumps(config, sort_keys=True).encode()))
    hashes, errors = {}, []
    for rank in report['ranks']:
        for j, frame in enumerate(rank.get('microbatch_checks', [rank])):
            assert set(frame['output_sha256']) == quality.OUTPUTS
            for name, value in frame['output_sha256'].items():
                hashes[j, rank['rank'], name] = value
            for name, experts in frame.get('fixed_owner_dw', {}).items():
                for e in experts:
                    errors.append(dict(job=directory.name, frame=j, rank=rank['rank'], param=name, **e))
    assert len(hashes) == 32 * 8 * summary['frames']
    return dict(job=directory.name, mode=job['mode'], trial=trial, identity=ident,
                summary=summary, hashes=hashes, errors=errors)


def paired(block, jobs):
    jobs = sorted(jobs, key=lambda j: j['trial']['started_ns'])
    order = jobs[0]['trial']['order']
    if any(j['trial']['order'] != order for j in jobs):
        raise ValueError('conflicting declared orders')
    if len({j['trial']['started_ns'] for j in jobs}) != len(jobs):
        raise ValueError('ambiguous start order')
    if [j['mode'] for j in jobs] != order:
        raise ValueError('missing, duplicate or out-of-order modes')
    identity = jobs[0]['identity']
    if any(j['identity'] != identity for j in jobs):
        raise ValueError('mismatched policy, workload, capacity or environment')
    modes = {j['mode']: j for j in jobs}
    pairs, hashes = [], []
    for (baseline, candidate), scope in SCOPES.items():
        if not {baseline, candidate} <= modes.keys():
            continue
        a, b = modes[baseline], modes[candidate]
        common = dict(block_id=block, order=','.join(order), baseline_job=a['job'], candidate_job=b['job'])
        for name in sorted(quality.OUTPUTS):
            keys = [k for k in a['hashes'] if k[2] == name]
            same = sum(a['hashes'][k] == b['hashes'][k] for k in keys)
            hashes.append(dict(**common, case=identity['case'], param=name, rank_frames=len(keys),
                               same_hash=same, different_hash=len(keys) - same))
        for boundary in BOUNDARIES:
            for phase in PHASES:
                x, y = (j['summary'][boundary][phase] for j in (a, b))
                t0, t1 = x['p50_ms'], y['p50_ms']
                pairs.append(dict(**identity, baseline=baseline, candidate=candidate, scope=scope,
                                  boundary=boundary, phase=phase, **common, baseline_ms=t0, candidate_ms=t1,
                                  speedup=t0 / t1, delta_latency_pct=100 * (t1 / t0 - 1),
                                  baseline_mean_ms=x['mean_ms'], candidate_mean_ms=y['mean_ms']))
    return pairs, hashes


def summarize_pairs(pairs):
    groups = defaultdict(list)
    for row in pairs:
        groups[tuple((k, row[k]) for k in GROUP)].append(row)
    for key, rows in groups.items():
        a, b = (np.array([r[f'{side}_mean_ms'] for r in rows]) for side in ('baseline', 'candidate'))
        # Resample complete blocks together. Ranks and profiler rounds are not independent draws.
        bounds = [None, None]
        if len(rows) >= 3:
            sample = np.random.default_rng(203191).integers(len(rows), size=(5000, len(rows)))
            bounds = np.percentile(a[sample].sum(1) / b[sample].sum(1), [2.5, 97.5])
        yield dict(key, blocks=len(rows), block_ids='|'.join(r['block_id'] for r in rows),
                   speedup=median(r['speedup'] for r in rows),
                   delta_latency_pct=median(r['delta_latency_pct'] for r in rows),
                   baseline_mean_ms=mean(a), candidate_mean_ms=mean(b),
                   aggregate_speedup=a.sum() / b.sum(), aggregate_ci_low=bounds[0], aggregate_ci_high=bounds[1])


def weighted(comparisons):
    groups = defaultdict(dict)
    for row in comparisons:
        case = row['case']
        if case not in WEIGHTS or row['phase'] != 'complete' or row['route'] != WEIGHTS[case][1]:
            continue
        # Different default receive capacities are different experimental settings.
        fields = [k for k in GROUP if k not in ('case', 'route', 'reference')]
        groups[tuple((k, row[k]) for k in fields)].setdefault(case, []).append(row)
    for key, found in groups.items():
        ready = found.keys() == WEIGHTS.keys() and all(len(v) == 1 for v in found.values())
        values = [None, None]
        if ready:
            values = [sum(w * found[c][0][side + '_mean_ms'] for c, (w, _) in WEIGHTS.items()) / 15200
                      for side in ('baseline', 'candidate')]
        yield dict(key, cases=len(found), complete=ready, missing='|'.join(sorted(WEIGHTS.keys() - found.keys())),
                   baseline_weighted_ms=values[0], candidate_weighted_ms=values[1],
                   speedup=values[0] / values[1] if ready else None)


def export(root):
    tables = {name: [] for name in ('performance', 'dw_errors', 'blocks', 'cross_mode_hashes', 'exclusions')}
    groups, invalid = defaultdict(list), set()

    def exclude(name, block, reason):
        tables['exclusions'].append(dict(job=name, block_id=block, reason=reason))

    for path in sorted(root.glob('*/job.json')):
        folder = path.parent
        block = None
        try:
            job = read(path)
            if job.get('probe_only') or job.get('timer'):
                continue
            block = job.get('trial', {}).get('block_id')
            record = validated(folder, job)
        except (OSError, ValueError, AssertionError, KeyError, TypeError, IndexError) as error:
            exclude(folder.name, block, f'{type(error).__name__} {error}')
            if block:
                invalid.add(block)
            continue
        if block:
            groups[block].append(record)
        else:
            exclude(folder.name, None, 'valid standalone run, excluded from cross-mode pairing')
        s = record['summary']
        tables['dw_errors'].extend(record['errors'])
        for boundary in BOUNDARIES:
            for phase in PHASES:
                tables['performance'].append(dict(job=folder.name, block_id=block, mode=job['mode'],
                    **record['identity'], boundary=boundary, phase=phase, window_mib=s['max_window_mib'],
                    max_unsplit_dw_relative_l2=s['max_unsplit_dw_relative_l2'],
                    dw_p99_relative_l2=s.get('dw_p99_relative_l2'), **s[boundary][phase]))
    for block, members in groups.items():
        try:
            if block in invalid:
                raise ValueError('block includes a failed or invalid run')
            pairs, hashes = paired(block, members)
        except ValueError as error:
            for record in members:
                exclude(record['job'], block, str(error))
            continue
        tables['blocks'].extend(pairs)
        tables['cross_mode_hashes'].extend(hashes)
    tables['comparisons'] = list(summarize_pairs(tables['blocks']))
    tables['weighted'] = list(weighted(tables['comparisons']))
    for name, rows in tables.items():
        with (root / (name + '.csv')).open('w', encoding='utf-8-sig', newline='') as f:
            if rows:
                writer = csv.DictWriter(f, list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        print(name, len(rows))
    if not tables['comparisons']:
        if tables['performance']:
            print('See performance.csv for individual runs. Use compare_on.py BASE CANDIDATE for ON iterations.')
        print('No complete cross-mode blocks. See exclusions.csv.')
    return tables


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', type=Path, default=run.HERE / 'results')
    args = ap.parse_args()
    args.root.mkdir(exist_ok=True)
    export(args.root)
