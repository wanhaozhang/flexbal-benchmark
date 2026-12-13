"""Rebuild the 66 frozen synthetic controls. The 12 external replays are optional."""
import argparse
import csv
import hashlib
import io
import json
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import generate
import routes

ROOT = generate.P
SPECS = json.loads((ROOT / 'extras.json').read_bytes())
SEED = 203191


def controls(base):
    # Source and co-selection transforms from the December EP32 CPU kit.
    below = base('below')
    above = below.copy()
    hot = np.bincount(below.ravel() // 8).argmax()
    valid = (above // 8 != hot) & ~(above == hot * 8).any(axis=2, keepdims=True)
    above[tuple(np.argwhere(valid)[0])] = hot * 8
    yield 'edge0', below
    yield 'edge1', above
    p90, clustered = base('p90'), base('cluster90')
    yield 'base90', p90
    yield 'cl90', clustered
    order = np.argsort(p90[:, :, 0] // 8, axis=1, kind='stable')
    yield 'order90', np.take_along_axis(p90, order[:, :, None], axis=1)
    rng = np.random.default_rng(SEED)
    yield 'clshuffle', np.stack([rng.permutation(x) for x in clustered])
    yield 'co90', co_select(p90)
    local = prefer_home(p90)
    yield 'local90', local
    yield 'rotate90', np.roll(local, 8, axis=0)
    yield 'rand90', base('random90')


def co_select(ids):
    """Swap two legal IDs within a source when the pair touches fewer home ranks."""
    rng = np.random.default_rng(SEED)
    result = ids.copy()
    for x in result:
        for _ in range(28):
            i, j = rng.permutation(4096).reshape(2, -1)
            m, n = rng.integers(8, size=(2, 2048))
            u, v = x[i, m], x[j, n]
            left, right = x[i], x[j]
            legal = ~((left == v[:, None]).any(1) | (right == u[:, None]).any(1))
            single_u = (left // 8 == u[:, None] // 8).sum(1) == 1
            single_v = (right // 8 == v[:, None] // 8).sum(1) == 1
            has_v = (left // 8 == v[:, None] // 8).any(1)
            has_u = (right // 8 == u[:, None] // 8).any(1)
            gain = single_u.astype(int) + single_v + has_v + has_u - 2
            ok = legal & (u // 8 != v // 8) & (gain > 0)
            x[i[ok], m[ok]], x[j[ok], n[ok]] = v[ok], u[ok]
    return result


def prefer_home(ids):
    rng = np.random.default_rng(SEED)
    rows = rng.permutation(ids.reshape(-1, 8))
    hits = np.stack([(rows // 64 == node).sum(1) for node in range(4)], axis=1)
    prefs = np.argsort(-(hits + rng.random(hits.shape) * 0.01), axis=1)
    chosen = np.full(len(rows), -1)
    for pref in prefs.T:
        for node in range(4):
            candidates = np.flatnonzero((chosen < 0) & (pref == node))
            space = 8 * 4096 - (chosen == node).sum()
            best = np.argsort(-hits[candidates, node], kind='stable')[:space]
            chosen[candidates[best]] = node
    assert (chosen >= 0).all()
    return np.stack([rng.permutation(rows[chosen == j]) for j in range(4)]).reshape(ids.shape)


def projected(spec):
    rng = np.random.default_rng(spec['seed'])
    v = np.array(spec['counts'], dtype=np.int64)
    ids = np.stack([routes.reconstruct(c, rng) for c in routes.distribute(v, 4096)])
    return rng.permutation(ids.reshape(-1, 8)).reshape(ids.shape)


def external(spec, v1, archive):
    if archive:
        with zipfile.ZipFile(archive) as source:
            name = 'reference/routes/extra_' + spec['alias'][:2] + 'src.npy'
            if source.getinfo(name).file_size > 5 * 1024**2:
                raise ValueError('Oversized route')
            data = source.read(name)
    else:
        data = (v1 / 'routes' / (spec['projection'] + '.npy')).read_bytes()
    original = next(s for s in SPECS if s['alias'] == spec['alias'][:2] + 'src')
    if hashlib.sha256(data).hexdigest() != original['sha']:
        raise ValueError('Unexpected external input ' + spec['alias'])
    ids = np.load(io.BytesIO(data), allow_pickle=False)
    return ids if spec['source'] == 'src' else generate.shuffle(ids, spec['seed'])


def build(out, v1=None, archive=None, ref=ROOT / 'reference'):
    if out.exists():
        raise FileExistsError(f'{out} already exists. Use --out to build a separate copy.')
    with (ref / 'manifest.csv').open(encoding='utf-8-sig') as f:
        records = {r['alias']: r for r in csv.DictReader(f)}

    def base(alias):
        rec = records[alias]
        assert routes.sha(ref / rec['route_path']) == generate.tags[rec['case']]['sha']
        return np.load(ref / rec['route_path'], allow_pickle=False)

    variants = dict(controls(base))
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        dest = Path(tmp) / 'data'
        add, finish = generate.writer(dest)
        for spec in SPECS:
            alias = spec['alias']
            if alias in variants:
                ids = variants[alias]
            elif 'counts' in spec:
                ids = projected(spec)
            elif v1 or archive:
                ids = external(spec, v1, archive)
            else:
                continue
            name = 'extra_' + alias
            add(alias, name, spec['projection'], spec['source'], [spec['key']],
                [np.ascontiguousarray(ids)], [spec['seed']])
            if routes.sha(dest / 'routes' / (name + '.npy')) != spec['sha']:
                raise ValueError('Frozen route hash mismatch for ' + alias)
        finish()
        dest.rename(out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--v1', type=Path, help='Local V1 directory with six dodoco inputs')
    group.add_argument('--archive', type=Path, help='Local FlexBal_EP32_78_inputs.zip')
    parser.add_argument('--out', type=Path, default=ROOT / 'extensions')
    args = parser.parse_args()
    build(args.out, args.v1, args.archive)
