"""Compare two explicit Timer-OFF ON jobs. No mode mixing or automatic baseline selection."""
import argparse
from pathlib import Path

import analyze
import quality
import run


def load_job(path):
    job = analyze.read(path / 'job.json')
    if (job.get('timer') or job.get('probe_only') or job['mode'] != 'on'
            or job['case'] not in run.DAILY_CASES or job['frames'] != 1 or not job.get('trial')):
        raise ValueError(f'{path}: expected one completed static P50/P90 ON performance job')
    alias = next(k for k, name in run.CASES.items() if name == job['case'])
    rec = run.check_inputs(alias)
    if job['route_sha256'] != rec['route_sha256']:
        raise ValueError('Route differs from frozen input')
    record = analyze.validated(path, job)
    lock = analyze.read(path / 'source_lock.json')
    runtime = analyze.read(path / 'runtime.json')
    if not runtime['wheel_sha256'] or not lock['files']:
        raise ValueError('Missing wheel or driver evidence')
    report = analyze.read(path / 'report.json')
    ranks = report['ranks']
    quality.validate_placement(ranks, run.ROOTS[alias] / rec['meta_path'], 'on')
    record['driver'] = lock['files']
    record['layout'] = [{key: r[key] for key in ('physical_slot_counts', 'replica_copies',
                         'plan_digest', 'identity_execution')} for r in ranks]
    if not all(r['plan_digest'] for r in ranks):
        raise ValueError('Missing plan digest')
    return record


def compare(base, candidate):
    a, b = map(load_job, (base, candidate))
    if a['trial']['started_ns'] == b['trial']['started_ns']:
        raise ValueError('Expected two distinct launches')
    x, y = a['identity'], b['identity']
    changed = [key for key in analyze.IDENTITY if key not in ('commit', 'source_tree', 'wheel')
               and x[key] != y[key]]
    changed.extend(key for key in ('driver', 'layout', 'hashes') if a[key] != b[key])
    if changed:
        raise ValueError('Not a like-for-like kernel comparison. Changed: ' + ', '.join(changed))
    rows = []
    for boundary in analyze.BOUNDARIES:
        for phase in analyze.PHASES:
            left, right = (j['summary'][boundary][phase] for j in (a, b))
            rows.append(dict(boundary=boundary, phase=phase, base=left, candidate=right,
                             delta_us=(right['p50_ms'] - left['p50_ms']) * 1000,
                             speedup=left['p50_ms'] / right['p50_ms']))
    return x, y, rows


def display(x, y, rows):
    print(f"{x['case']} ON, capacity {x['cap']}, nodes {x['nodes']}, timer OFF")
    for name, item in (('base', x), ('candidate', y)):
        print(name, item['commit'], 'wheel', item['wheel'][:12])
    if x['wheel'] == y['wheel']:
        print('Same wheel. Treat this as a repeatability check.')
    print('scope      phase       P50 ms base->test   delta us   speedup    P95 ms base->test   MFU % base->test')
    for row in rows:
        a, b = row['base'], row['candidate']
        print(f"{row['boundary']:10} {row['phase']:9} {a['p50_ms']:8.4f}->{b['p50_ms']:7.4f} "
              f"{row['delta_us']:+9.1f} {row['speedup']:8.4f}x  {a['p95_ms']:7.4f}->{b['p95_ms']:7.4f} "
              f"   {a['mfu_pct']:6.2f}->{b['mfu_pct']:6.2f}")
    print('One launch per version. Negative delta = faster. This does not measure Fixed vs ON.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('base', type=Path)
    parser.add_argument('candidate', type=Path)
    args = parser.parse_args()
    try:
        display(*compare(args.base, args.candidate))
    except (ValueError, OSError, AssertionError, KeyError, TypeError, IndexError) as error:
        parser.error(f'{type(error).__name__}: {error}')
