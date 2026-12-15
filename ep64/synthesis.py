"""EP32 P50corr synthesis generalized to EP64. Preserve the source and sequence RNG order."""

import numpy as np
from planner import E, K, M, R


def distribute(v, m):
    """Synthetic per-source near-uniform count, exact row and column margins."""
    c = np.repeat((v // R)[None, :], R, axis=0)
    offset = 0
    for e, k in enumerate(v % R):
        c[(np.arange(k) + offset) % R, e] += 1
        offset = (offset + int(k)) % R
    assert np.array_equal(c.sum(0), v) and np.all(c.sum(1) == m * K) and c.max() <= m
    return c


def reconstruct(c, rng, rounds=32):
    m = int(c.sum()) // K
    assert c.shape == (E,) and c.sum() == m * K and c.min() >= 0 and c.max() <= m
    es = rng.permutation(E)
    a = np.repeat(es, c[es]).reshape(K, m).T.copy().astype(np.int32)
    for _ in range(rounds):
        u, v = rng.permutation(m)[: m // 2 * 2].reshape(-1, 2).T
        x = rng.integers(K, size=len(u))
        y = rng.integers(K, size=len(u))
        p = a[u, x].copy()
        q = a[v, y].copy()
        ok = (p != q) & ~(a[u] == q[:, None]).any(1) & ~(a[v] == p[:, None]).any(1)
        a[u[ok], x[ok]] = q[ok]
        a[v[ok], y[ok]] = p[ok]
    a = a[rng.permutation(m)]
    a = np.take_along_axis(a, np.argsort(rng.random(a.shape), axis=1), axis=1)
    assert np.array_equal(np.bincount(a.ravel(), minlength=E), c) and np.all(
        np.diff(np.sort(a, axis=1), axis=1) > 0
    )
    return a


def count_routes(a, m):
    assert a.shape == (R, m, K) and a.dtype == np.int32 and a.min() >= 0 and a.max() < E
    assert np.all(np.diff(np.sort(a, axis=-1), axis=-1) > 0)
    c = np.stack([np.bincount(t.ravel(), minlength=E) for t in a])
    assert np.all(c.sum(1) == m * K) and c.max() <= m
    return c


def make(v, seed):
    rng = np.random.default_rng(seed)
    return np.stack([reconstruct(c, rng) for c in distribute(v, 4096)])


def assign(base, rng):
    """Swap complete Top8 rows between equally sized sources using rank/expert affinity."""
    affinity = rng.integers(-1000, 1001, size=(R, E), dtype=np.int32)
    rows = rng.permutation(base.reshape(-1, 8))
    source = np.arange(len(rows)) // 4096
    for percent in (100, 100, 50):
        i, j = rng.permutation(len(rows)).reshape(2, -1)
        s, t = source[i, None], source[j, None]
        gain = (
            affinity[s, rows[j]] + affinity[t, rows[i]] - affinity[s, rows[i]] - affinity[t, rows[j]]
        ).sum(1)
        swap = (gain > 0) & (rng.integers(100, size=len(gain)) < percent)
        rows[i[swap]], rows[j[swap]] = rows[j[swap]], rows[i[swap]]
    return rows.reshape(R, M, K)


def sequence(ids, rng):
    """Order within each source. Preserve all source quotas and every row's Top8 order."""
    out = np.empty_like(ids)
    # Requested overlap 0..4. Scarce matches can force a smaller realized overlap.
    target = np.searchsorted([5, 20, 53, 73, 100], rng.integers(100, size=(M, R)), side="right").astype(
        np.int16
    )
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
    return np.sort(np.ascontiguousarray(ids.reshape(-1, 8)).view("V32").ravel())
