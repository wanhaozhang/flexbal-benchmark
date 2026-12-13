"""Print foreground commands only. Does not connect to the lab or launch jobs."""
import argparse
import datetime
import re
import run
from extras import SPECS


def commands(prefix, suite, nodes):
    if not re.fullmatch('[A-Za-z0-9_.-]{1,55}', prefix):
        raise ValueError('Choose a short alphanumeric prefix')
    if not re.fullmatch('[1235678]{4}', nodes) or len(set(nodes)) != 4:
        raise ValueError('Expected four distinct hosts')
    panel = [r['alias'] for r in SPECS if r['weight']]
    cases = {'first': ['p90'], 'network': ['local90', 'rotate90'], 'return': ['maxout'],
             'panel': panel}[suite]
    if not set(cases) <= run.CASES.keys():
        raise ValueError('Generate extensions first with python -B extras.py')
    modes = ['native', 'fixed', 'on'] if suite == 'first' else ['fixed', 'on']
    cap = max(int(run.RECORDS[case]['native_capacity']) for case in cases)
    for case in cases:
        for i in range(len(modes)):
            order = modes[i:] + modes[:i]
            for mode in order:
                yield (f'python -B run.py {case}-{mode} --nodes {nodes} --capacity {cap} '
                       f'--block-id {prefix}-{case}-{i+1} --order "{",".join(order)}"')
    if suite == 'first':
        yield f'python -B run.py balanced-on --nodes {nodes} --capacity {cap}'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prefix', default=datetime.datetime.now().strftime('%Y%m%d-%H%M%S'))
    parser.add_argument('--suite', choices=['first', 'network', 'return', 'panel'], default='first')
    parser.add_argument('--nodes', default='1256')
    args = parser.parse_args()
    for cmd in commands(args.prefix, args.suite, args.nodes):
        print(cmd)
