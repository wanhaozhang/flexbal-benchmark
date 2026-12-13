"""One frozen P50 replay with synthetic source skew and short-range token locality."""
import argparse
import tempfile
from pathlib import Path

import numpy as np

import generate
import routes

ROOT = generate.P / 'calibrated'
ALIAS = 'p50corr'
NAME = 'dev_p50_corr'
SEED = 20261216
SHA = '6f80711cf8074b2adf8fdda56ec79b68b2e8196e14bfd50ec0fbac214208e1a8'


def assign(base, rng):
    """Swap complete Top8 rows between equally sized sources using rank/expert affinity."""
    affinity = rng.integers(-1000, 1001, size=(32, 256), dtype=np.int32)
    rows = rng.permutation(base.reshape(-1, 8))
    source = np.arange(len(rows)) // 4096
    for percent in (100, 100, 50):
        i, j = rng.permutation(len(rows)).reshape(2, -1)
        s, t = source[i, None], source[j, None]
        gain = (affinity[s, rows[j]] + affinity[t, rows[i]]
                - affinity[s, rows[i]] - affinity[t, rows[j]]).sum(1)
        swap = (gain > 0) & (rng.integers(100, size=len(gain)) < percent)
        rows[i[swap]], rows[j[swap]] = rows[j[swap]], rows[i[swap]]
    return rows.reshape(32, 4096, 8)


def sequence(ids, rng):
    """Order within each source. Preserve all source quotas and every row's Top8 order."""
    out = np.empty_like(ids)
    # Requested overlap 0..4. Scarce matches can force a smaller realized overlap.
    target = np.searchsorted([5, 20, 53, 73, 100], rng.integers(100, size=(4096, 32)),
                             side='right').astype(np.int16)
    for rank, block in enumerate(ids):
        present = np.zeros((256, 4096), np.uint8)
        present[block, np.arange(4096)[:, None]] = 1
        used = np.zeros(4096, bool)
        context = np.zeros(4096, np.int16)
        row = 0
        for j in range(4096):
            out[rank, j] = block[row]
            used[row] = True
            if j == 4095:
                break
            matches = present[block[row]].sum(0, dtype=np.int16)
            # Context decays by ~1/16 per token. Its maximum (1024) only breaks
            # ties between candidates at the same distance from the target.
            score = context - 2000 * np.abs(matches - target[j, rank])
            score[used] = -30000
            row = score.argmax()
            context += matches * 8 - (context >> 4)
            if rng.integers(160) == 0:
                context.fill(0)
        assert used.all()
        # Avoid synchronizing the depletion of candidates at the end of all ranks.
        out[rank] = np.roll(out[rank], int(rng.integers(4096)), axis=0)
    return out


def row_keys(ids):
    return np.sort(np.ascontiguousarray(ids.reshape(-1, 8)).view('V32').ravel())


def profile(base, ids):
    src = routes.count_routes(ids, 4096)
    old = routes.count_routes(base, 4096)
    np.testing.assert_array_equal(row_keys(base), row_keys(ids))
    np.testing.assert_array_equal(src.sum(0), old.sum(0))
    alloc, _ = routes.moon(src.sum(0), 4096)
    np.testing.assert_array_equal(alloc, routes.moon(old.sum(0), 4096)[0])
    mat = routes.traffic(src, alloc)
    node = np.arange(32) // 8
    peers = mat[node[:, None] != node[None, :]]
    hits = (ids[:, :-1, :, None] == ids[:, 1:, None, :]).sum((2, 3))
    return dict(peak=int(peers.max()), cv=float(peers.std() / peers.mean()),
                cross=int(peers.sum()), adj=float(hits.mean()), adj3=float((hits >= 3).mean()))


def build(dest=ROOT, reference=generate.P / 'reference'):
    if dest.exists():
        raise FileExistsError(dest)
    recipe = generate.tags['dev_p50']
    path = reference / 'routes' / 'dev_p50.npy'
    if routes.sha(path) != recipe['sha']:
        raise ValueError('Expected the frozen dev_p50 route')
    base = np.load(path)
    rng = np.random.default_rng(SEED)
    assigned = assign(base, rng)
    ids = sequence(assigned, rng)
    np.testing.assert_array_equal(routes.count_routes(ids, 4096), routes.count_routes(assigned, 4096))
    print(profile(base, ids))
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        root = Path(tmp) / 'data'
        add, finish = generate.writer(root)
        add(ALIAS, NAME, 'rank', 'correlated', [recipe['frames'][0]['key']], [ids], [SEED])
        finish()
        actual = routes.sha(root / 'routes' / (NAME + '.npy'))
        if actual != SHA:
            raise ValueError(f'Calibrated route drift: {actual}')
        root.rename(dest)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, default=ROOT)
    build(ap.parse_args().out)
