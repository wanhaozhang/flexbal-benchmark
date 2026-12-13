"""Print one calibrated P50 ON job by default. Never connects to the lab or launches jobs."""
import argparse
import datetime
import re
import run
from extras import SPECS


def commands(prefix, suite, nodes, batch=None):
    if not re.fullmatch('[A-Za-z0-9_.-]{1,55}', prefix):
        raise ValueError('Choose a short alphanumeric prefix')
    if not re.fullmatch('[1235678]{4}', nodes) or len(set(nodes)) != 4:
        raise ValueError('Expected four distinct hosts')
    if batch is not None and suite != 'panel':
        raise ValueError('--batch is only valid for the final panel')
    if suite in ('first', 'check'):
        # Keep the primary job identical in both plans. A single ON run measures
        # latency/MFU, it cannot stand in for a matched Fixed -> ON comparison.
        if 'p50corr' not in run.RECORDS:
            raise ValueError('Generate the calibrated input once with python -B p50_corr.py')
        for case in (('p50corr',) if suite == 'first' else ('p50corr', 'p90')):
            cap = run.resolve_capacity(run.RECORDS[case])
            yield f'python -B run.py {case}-on --nodes {nodes} --capacity {cap}'
        return

    panel = [r['alias'] for r in SPECS if r['weight']]
    cases = {'network': ['local90', 'rotate90'], 'return': ['maxout'], 'panel': panel}[suite]
    if not set(cases) <= run.CASES.keys():
        raise ValueError('Generate extensions first with python -B extras.py')
    modes = ['fixed', 'on']
    # Calculate capacity before slicing so every batch has the same workload contract.
    cap = max(int(run.RECORDS[case]['native_capacity']) for case in cases)
    if batch is not None:
        if not 1 <= batch <= len(panel) // 2:
            raise ValueError('Expected a two-case panel batch in 1..24')
        cases = cases[2 * (batch - 1):2 * batch]
    for case in cases:
        for i in range(len(modes)):
            order = modes[i:] + modes[:i]
            for mode in order:
                yield (f'python -B run.py {case}-{mode} --nodes {nodes} --capacity {cap} '
                       f'--block-id {prefix}-{case}-{i+1} --order "{",".join(order)}"')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prefix', default=datetime.datetime.now().strftime('%Y%m%d-%H%M%S'))
    parser.add_argument('--suite', choices=['first', 'check', 'panel', 'network', 'return'], default='first',
                        help='first: calibrated P50 ON only (default). check: calibrated P50 ON and P90 ON. panel: final evaluation.')
    parser.add_argument('--batch', type=int, help='Print only two of the 48 final panel cases (1..24)')
    parser.add_argument('--nodes', default='1256')
    args = parser.parse_args()
    try:
        for cmd in commands(args.prefix, args.suite, args.nodes, args.batch):
            print(cmd)
    except ValueError as error:
        parser.error(str(error))
