"""CPU predictions in routed rows and slot groups, not measured wire traffic."""
import argparse
import csv
from pathlib import Path

import numpy as np
import run
import routes
import generate
from extras import SPECS


def network(mat, prefix):
    nodes = mat.reshape(4, 8, 4, 8).sum((1, 3))
    np.fill_diagonal(nodes, 0)
    source, dest = np.unravel_index(nodes.argmax(), nodes.shape)
    return {prefix + '_' + k: v for k, v in dict(
        cross_rows=int(nodes.sum()), max_directed_node_pair=int(nodes.max()),
        busiest_pair=f'{source}->{dest}', max_node_ingress=int(nodes.sum(0).max()),
        max_node_egress=int(nodes.sum(1).max())).items()}


def describe(ids, counts, alloc, stats, fixed, on):
    remote = np.arange(256)[:, None] // 64 != np.arange(32)[None, :] // 8
    copies = remote & (alloc > 0)
    fixed_stats, on_stats = network(fixed, 'fixed'), network(on, 'on')
    cross = fixed_stats['fixed_cross_rows']
    delta = round(100 * (on_stats['on_cross_rows'] / cross - 1), 5) if cross else None
    first = ids[:, :, 0] // 8
    distinct = 1 + np.count_nonzero(np.diff(np.sort(ids // 8, axis=2), axis=2), axis=2)
    return dict(fixed_peak=int(counts.reshape(32, 8).sum(1).max()), peak=stats['plan_peak'],
                logical_peak=int(counts.max()), max_slot=int(alloc.max()), replicas=stats['replicas'],
                cross_replicas=int(copies.sum()), cross_replica_rows=int(alloc[remote].sum()),
                max_guest_slots=stats['max_helper_copies'], max_owner_cross_replicas=int(copies.reshape(32, 8, 32).sum((1, 2)).max()),
                max_expert_guests=int(((alloc > 0) & (np.arange(256)[:, None] // 8 != np.arange(32))).sum(1).max()),
                small_replicas=stats['small_replicas'], moved_fraction=stats['moved_fraction'],
                max_m256_tiles=int(((alloc + 255) // 256).sum(0).max()),
                max_dw_k64_groups=int(((alloc + 63) // 64).sum(0).max()),
                mean_distinct_homes=round(float(distinct.mean()), 5),
                adjacent_same_first_home=round(float((first[:, 1:] == first[:, :-1]).mean()), 5),
                **fixed_stats, **on_stats, cross_delta_pct=delta)


def audit():
    specs = {s['alias']: s for s in SPECS}
    result = []
    for alias, root in run.ROOTS.items():
        rec = run.check_inputs(alias)
        spec = specs.get(alias, {})
        if root == run.HERE / 'extensions':
            assert spec['sha'] == rec['route_sha256'] and rec['case'] == 'extra_' + alias
        ids = np.load(root / rec['route_path'], allow_pickle=False)
        nf = int(rec['frames'])
        assert ids.shape == ((32, 4096, 8) if nf == 1 else (5, 32, 4096, 8))
        peak = 0
        with np.load(root / rec['meta_path'], allow_pickle=False) as meta:
            for j, array in enumerate(ids.reshape(nf, 32, 4096, 8)):
                c = routes.count_routes(array, 4096)
                v = c.sum(0)
                a, stats = routes.moon(v, 4096)
                fixed, on = c.reshape(32, 32, 8).sum(2), routes.traffic(c, a)
                peak = max(peak, routes.load_stats(v, 4096)['native_capacity'])
                for name, expected in dict(source_counts=c, global_counts=v, allocation_cpu=a,
                                           peer_rows_off=fixed, peer_rows_on_cpu=on).items():
                    actual = meta[name] if nf == 1 else meta[name][j]
                    assert np.array_equal(actual, expected), (alias, j, name)
                result.append(dict(alias=alias, frame=j, weight=spec.get('weight', 0),
                                   capacity=rec['native_capacity'], **describe(array, v, a, stats, fixed, on)))
        assert peak == int(rec['native_capacity'])
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=run.HERE / 'checked' / 'topology.csv')
    args = parser.parse_args()
    rows = audit()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('w', encoding='utf8', newline='') as stream:
        writer = csv.DictWriter(stream, list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    print(len(rows), 'frames verified', args.out)
