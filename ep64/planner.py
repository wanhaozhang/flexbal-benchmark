"""NumPy reference for the EP64 device greedy policy, 4 home + 4 guest slots."""

import hashlib

import numpy as np

R, E, M, K, H, NODE = 64, 256, 4096, 8, 4, 8
AVG = M * K
HOME = np.arange(E) // H
CROSS = np.arange(R)[:, None] // NODE != np.arange(R)[None, :] // NODE


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def placement(v):
    """moonep_rank.cpp. EP32-only small-fragment retention is disabled here."""
    loads = v.reshape(R, H).sum(1)
    a = np.zeros((E, R), np.int64)
    a[np.arange(E), HOME] = v
    if loads.max() * 100 <= AVG * 115:
        return a
    balance = loads - AVG
    transfers = [[] for _ in range(R)]
    # Each receiver is filled exactly once. A donor can later become a receiver.
    while True:
        owner = int(balance.argmax())
        if balance[owner] <= 0:
            break
        dest = int(balance.argmin())
        count = -int(balance[dest])
        require(count > 0, "non-conserving input")
        balance[owner] -= count
        balance[dest] = 0
        transfers[owner].append((-count, dest))
    for owner, pieces in enumerate(transfers):
        if not pieces:
            continue
        remaining = v[owner * H : (owner + 1) * H].tolist()
        for neg, dest in sorted(pieces):
            need = -neg
            while need:
                largest = max(remaining)
                j = remaining.index(largest)
                take = min(need, largest)
                require(take > 0, "owner exhausted")
                e = owner * H + j
                a[e, owner] -= take
                a[e, dest] += take
                remaining[j] -= take
                need -= take
    require(np.all(a.sum(0) == AVG), "unexpected greedy imbalance")
    return a


def features(v, a):
    loads = v.reshape(R, H).sum(1)
    e, d = np.nonzero(a)
    owner = e // H
    guest = owner != d
    return {
        "rank_peak": loads.max() / AVG,
        "node_peak": loads.reshape(-1, NODE).sum(1).max() / (NODE * AVG),
        "expert_peak": v.max() / (AVG / H),
        "moved": a[e[guest], d[guest]].sum() / v.sum(),
        "replicas": int(guest.sum()),
        "cross_replicas": int((owner // NODE != d // NODE).sum()),
        "max_out": int(np.bincount(owner[guest], minlength=R).max()),
        "max_in": int(np.bincount(d[guest], minlength=R).max()),
        "hot_slot": int(a.max()),
        "max_tiles": int(((a + 255) // 256).sum(0).max()),
    }


def quota(src, a):
    """Largest remainder per destination, ties by ascending source."""
    q = np.zeros((R, E, R), np.int32)
    for e in range(E):
        left = src[:, e].copy().astype(np.int64)
        total = int(left.sum())
        for d in np.flatnonzero(a[e]):
            need = int(a[e, d])
            take, rem = np.divmod(left * need, total)
            take[np.argsort(-rem, kind="stable")[: need - int(take.sum())]] += 1
            q[:, e, d] = take
            left -= take
            total -= need
    np.testing.assert_array_equal(q.sum(2), src)
    np.testing.assert_array_equal(q.sum(0), a)
    return q


def plan(src, a, capacity):
    slots = np.full((R, 2 * H), -1, np.int32)
    slots[:, :H] = np.arange(E).reshape(R, H)
    rows = np.zeros_like(slots)
    for d in range(R):
        guests = sorted(np.flatnonzero((a[:, d] > 0) & (HOME != d)), key=lambda e: (-a[e, d], -e))
        require(len(guests) <= H, f"guest overflow rank {d}")
        slots[d, H : H + len(guests)] = guests
        used = slots[d] >= 0
        rows[d, used] = a[slots[d, used], d]
    require(rows.sum(1).max() <= capacity, "receive overflow")
    q = quota(src, a)
    # DeepEP balancing_plan.plan_from_quota v1 encoding.
    digest = hashlib.sha256(np.array([1, R, E, H, H, capacity], "<i8").tobytes())
    for x in (src, slots[:, H:], q, rows):
        digest.update(x.astype("<i4").tobytes())
    return slots, rows, q, digest.hexdigest()


def remap(ids, slots, q):
    lookup = np.full((E, R), -1, np.int32)
    d, j = np.nonzero(slots >= 0)
    lookup[slots[d, j], d] = d * 2 * H + j
    physical = np.empty_like(ids)
    for s, block in enumerate(ids):
        flat = block.ravel()
        order = np.argsort(flat, kind="stable")
        dest = np.repeat(np.tile(np.arange(R), E), q[s].ravel())
        physical[s].ravel()[order] = lookup[flat[order], dest]
    require(physical.min() >= 0, "missing slot")
    np.testing.assert_array_equal(slots.ravel()[physical], ids)
    return physical
