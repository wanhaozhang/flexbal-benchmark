"""Optional local re-audit of the 15,200 raw histograms. Does not write raw data."""
import argparse
import json
from pathlib import Path
import numpy as np
import routes
import generate
from extras import SPECS, SEED


def read_capture(folder):
    records = {}
    for path in sorted(folder.rglob('*.jsonl')):
        for line in path.read_bytes().splitlines():
            row = json.loads(line)
            data = row['metrics']
            for layer, mb, counts in zip(data['global_layer_id'], data['microbatch_id'],
                                         data['tokens_per_expert'], strict=True):
                key = row['rank'], row['iteration'], layer
                assert mb == 0 and key not in records
                records[key] = counts
    keys = sorted(records)
    assert len(keys) == 15200 and len({k[0] for k in keys}) == 8
    assert len({k[1] for k in keys}) == 100 and len({k[2] for k in keys}) == 19
    raw = np.asarray([records[k] for k in keys])
    assert raw.shape == (15200, 384) and raw.min() >= 0 and (raw.sum(1) == 1572864).all()
    return keys, routes.project(raw, 4096)


def verify(folder):
    assert __debug__
    keys, vectors = read_capture(folder)
    stats = []
    cross = np.arange(256)[:, None] // 64 != np.arange(32)[None, :] // 8
    guest = np.arange(256)[:, None] // 8 != np.arange(32)[None, :]
    for v in vectors:
        a, plan = routes.moon(v, 4096)
        remote = ((a > 0) & cross).reshape(32, 8, 32)
        home = a[np.arange(256), np.arange(256) // 8].reshape(32, 8)
        first = np.cumsum((home + 255) // 256, axis=1) <= 6
        stats.append(dict(**routes.load_stats(v, 4096), **plan,
                          first_small_ranks=int(((home > 0) & (home < 128) & first).any(1).sum()),
                          large_guest_slots=int(((a >= 8192) & guest).sum()),
                          max_remote_owner=int(remote.sum((1, 2)).max()),
                          max_split_per_expert=int(((a > 0) & guest).sum(1).max())))
    specs = {s['alias']: s for s in SPECS if 'counts' in s}
    rng = np.random.default_rng(SEED)
    sample = {}
    for t in range(4):
        group = [i for i, k in enumerate(keys) if k[1] // 25 == t]
        assert len(group) == 3800
        group.sort(key=lambda i: (stats[i]['rank_peak_rows'], keys[i]))
        for j, bucket in enumerate(np.array_split(group, 3)):
            ordered = sorted(bucket, key=lambda i: (stats[i]['moved_rows'], keys[i]))
            for k, cell in enumerate(np.array_split(ordered, 2)):
                for rep, index in enumerate(rng.choice(cell, 2, replace=False)):
                    sample[f's{t}{j}{k}{rep}'] = index, len(cell) / 2
    assert len(sample) == 48 and sum(w for _, w in sample.values()) == 15200
    for alias, spec in specs.items():
        if alias in sample:
            index, weight = sample[alias]
        else:
            index = max(range(len(keys)), key=lambda i: stats[i][spec['projection']])
            weight = 0
        assert list(keys[index]) == spec['key'] and weight == spec['weight'], (alias, keys[index])
        assert np.array_equal(vectors[index], spec['counts']), alias
    # Check the two existing development anchors against the full projection.
    for name in ('dev_p50', 'dev_p90'):
        frame, = generate.tags[name]['frames']
        index = keys.index(tuple(frame['key']))
        assert np.array_equal(vectors[index], frame['counts']), name
        assert index not in {i for i, _ in sample.values()}, 'Development record reused in final panel'
        for metric in ('rank_peak_ratio', 'moved_fraction', 'max_physical_expert_rows',
                       'first_small_ranks', 'large_guest_slots'):
            value = stats[index][metric]
            percentile = 100 * sum(row[metric] <= value for row in stats) / len(stats)
            print(name, metric, round(value, 6), f'percentile={percentile:.2f}')
    print(f'{len(keys)} CPU plans, {len(specs)} frozen selections verified')
    for metric in ('rank_peak_ratio', 'moved_fraction', 'max_remote_owner', 'max_physical_expert_rows'):
        full = np.mean([s[metric] for s in stats])
        estimate = sum(stats[i][metric] * w for i, w in sample.values()) / 15200
        print(metric, 'population', round(full, 6), 'sample', round(estimate, 6))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('capture', type=Path)
    verify(parser.parse_args().capture)
