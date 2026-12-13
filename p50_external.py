"""CPU-only P50 traffic audit and optional local Core12345 L52 import."""
import argparse
import csv
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np

import import_ids
import routes
import run

L52 = 'a4eb0d740d4eda95186db3767eac3ada4f20beb1e863ce851ebb472c0956ecae'
NODES = np.arange(32) // 8
CROSS = NODES[:, None] != NODES[None, :]


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def dodoco(root):
    checks = {file: sha for sha, file in
              (line.split(maxsplit=1) for line in (root / 'SHA256SUMS').read_text().splitlines())}
    for rec in read_csv(root / 'manifest.csv'):
        if rec['model'] != 'Qwen3.5-35B-A3B':
            continue
        folder = root / rec['path']
        for name in ('expert_counts_by_rank.csv', 'expert_counts.csv', 'send_matrices.csv'):
            path = folder / name
            assert routes.sha(path) == checks[path.relative_to(root).as_posix()]
        src = np.loadtxt(folder / 'expert_counts_by_rank.csv', dtype=np.int64, delimiter=',', skiprows=1)
        agg = np.loadtxt(folder / 'expert_counts.csv', dtype=np.int64, delimiter=',', skiprows=1)
        forward = {(int(r['step']), int(r['layer']), int(r['src_rank'])):
                   [int(r[f'to_rank_{d}']) for d in range(16)]
                   for r in read_csv(folder / 'send_matrices.csv')
                   if r['pass'] == 'forward' and int(r['step']) >= 8}
        assert len(forward) == len(src) == 5120 and len(agg) == 320
        factor = int(rec['dispatches_per_layer_per_step'])
        assert factor == 2 and (src[:, 3:] % factor == 0).all()
        counts = np.empty((8, 40, 16, 256), dtype=np.int64)
        for row in src:
            step, layer, rank = row[:3]
            assert 8 <= step <= 15 and 0 <= layer < 40 and 0 <= rank < 16
            v = row[3:] // factor
            assert np.array_equal(v.reshape(16, 16).sum(1), forward.pop((step, layer, rank)))
            counts[step - 8, layer, rank] = v
        assert not forward and len(np.unique(agg[:, :2], axis=0)) == 320
        for row in agg:
            assert np.array_equal(counts[row[0] - 8, row[1]].sum(0) * factor, row[2:])
        for s in range(0, 8, 2):
            for layer in range(40):
                key = f"dodoco_{rec['condition']}_l{layer}_s{s+8}-{s+9}"
                yield key, counts[s:s+2, layer].transpose(1, 0, 2).reshape(32, 256)


def core(root, group):
    meta = json.loads((root / f'{group}_meta.json').read_bytes())
    arr = np.load(root / f'{group}_prefill.npy', mmap_mode='r')
    assert meta['layers'] == list(range(3, 61)) and arr.dtype == np.uint8
    assert arr.shape == (58, meta['tokens'], 8)
    valid = np.ones(meta['tokens'] - 1, dtype=bool)
    end = 0
    for row in read_csv(root / f'{group}_requests.csv'):
        size = int(row['n_tokens'])
        assert int(row['token_offset']) == end and size >= 0
        if size and end:
            valid[end - 1] = False
        end += size
    assert end == meta['tokens']
    if group != 'livecodebench':
        assert end == 131072
        valid[4095::4096] = False
    for layer, ids in zip(meta['layers'], arr, strict=True):
        yield layer, ids, valid


def locality(ids, valid):
    ids = ids.reshape(-1, 8)
    assert (np.diff(np.sort(ids, axis=1), axis=1) > 0).all()
    shared = (ids[:-1, :, None] == ids[1:, None, :]).sum((1, 2))[valid]
    return dict(adj=shared.mean(), adj3=(shared >= 3).mean())


def traffic(c):
    assert c.shape == (32, 256) and (c.sum(1) == 32768).all() and 0 <= c.min() <= c.max() <= 4096
    v = c.sum(0)
    a, plan = routes.moon(v, 4096)
    measured = routes.traffic(c, a)[CROSS]
    uniform = routes.traffic(routes.distribute(v, 4096), a)[CROSS]
    return dict(ratio=v.reshape(32, 8).sum(1).max() / 32768, moved=plan['moved_fraction'],
                maxslot=a.max(), peak=measured.max(), flat_peak=uniform.max(),
                peak_factor=measured.max() / uniform.max(), cv=measured.std() / measured.mean(),
                abs_cross_change=abs(measured.sum() / uniform.sum() - 1))


def audit(data, out):
    rows = []
    for name in ('p50', 'random50', 'cluster50', 'p90', 'p50corr'):
        if name not in run.RECORDS:
            continue
        rec = run.check_inputs(name)
        ids = np.load(run.ROOTS[name] / rec['route_path'])
        rows.append(dict(group='bench', key=name, **traffic(routes.count_routes(ids, 4096)),
                         **locality(ids, np.arange(1, 131072) % 4096 != 0)))
    raw = dict(dodoco(data / 'dodoco_data'))
    assert len(raw) == 480
    for key, c in raw.items():
        rows.append(dict(group='dodoco', key=key, **traffic(c)))
    if 'd0src' in run.RECORDS:
        for j in range(6):
            alias = f'd{j}src'
            rec = run.check_inputs(alias)
            ids = np.load(run.ROOTS[alias] / rec['route_path'])
            np.testing.assert_array_equal(routes.count_routes(ids, 4096), raw[rec['projection']])
        print('Verified all six DODOCO source-count replays')
    for group in ('mmlu', 'mmlu_ZH_CN', 'livecodebench'):
        for layer, ids, valid in core(data / 'core_prefill', group):
            row = dict(group=group, key=layer, **locality(ids, valid))
            if group != 'livecodebench':
                row.update(traffic(routes.count_routes(ids.reshape(32, 4096, 8).astype(np.int32), 4096)))
            rows.append(row)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('x', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for label, groups in [('DODOCO', ('dodoco',)), ('Core', ('mmlu', 'mmlu_ZH_CN'))]:
        matched = [r for r in rows if r['group'] in groups and 1.5 <= r['ratio'] <= 2
                   and .09 <= r['moved'] <= .17]
        print(label, len(matched), {k: round(float(np.median([r[k] for r in matched])), 6)
                                    for k in rows[0] if k not in ('group', 'key') and matched and k in matched[0]})


def prepare(path, dest):
    ids = np.load(path, allow_pickle=False)
    routes.count_routes(ids, 4096)
    if hashlib.sha256(ids.tobytes()).hexdigest() != L52:
        raise ValueError('Expected the frozen contiguous mmlu_ZH_CN layer 52 IDs')
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        root = Path(tmp)
        np.save(root / 'ids.npy', ids, allow_pickle=False)
        # import_ids checks the NPY file hash, while the pool manifest hashes only ID bytes.
        index = root / 'index.csv'
        index.write_text('step,microbatch,layer,file,sha256\n0,0,52,ids.npy,' +
                         routes.sha(root / 'ids.npy') + '\n', encoding='ascii')
        import_ids.build(index, dest)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest='action', required=True)
    check = sub.add_parser('audit')
    check.add_argument('data', type=Path, help='Parent of dodoco_data/ and core_prefill/')
    check.add_argument('--out', type=Path, default=run.HERE / 'checked' / 'p50-external.csv')
    imp = sub.add_parser('import-l52')
    imp.add_argument('path', type=Path, help='Local mmlu_ZH_CN_l52_contig.npy')
    imp.add_argument('--out', type=Path, default=run.HERE / 'traces')
    args = ap.parse_args()
    if args.out.exists():
        ap.error(f'Output already exists: {args.out}')
    if args.action == 'audit':
        audit(args.data, args.out)
    else:
        prepare(args.path, args.out)
