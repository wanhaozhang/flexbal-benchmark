"""Shared by the pre-warmup gate and offline report replay."""
import math

DEFAULT_DW_RTOL = 0.02  # Engineering regression budget, not a training acceptance claim.
OUTPUTS = {'y', 'counts', 'dx', 'dtopk_weights', 'dw1', 'dw2', 'shared_dw1', 'shared_dw2'}
REVERSE_ORDER = ['F1', 'F2', 'B2', 'B1']


def validate_numeric(frame, rank, mode, limit, *, historical=False):
    if not math.isfinite(limit) or not 0 < limit <= 1:
        raise ValueError('Invalid unsplit dW budget')
    checks = frame.get('bitwise_equal', {})
    if set(checks) != OUTPUTS or not all(v is True for v in checks.values()):
        raise ValueError(f'Rank {rank} incomplete or failed bitwise checks')
    if not historical and frame.get('outputs_finite') is not True:
        raise ValueError(f'Rank {rank} missing or nonfinite outputs')
    errors = frame.get('fixed_owner_dw', {})
    if mode != 'native' and frame.get('identity_execution') is not True and not errors:
        raise ValueError(f'Rank {rank} missing unsplit dW')
    if not errors:
        return []
    if set(errors) != {'dw1', 'dw2'}:
        raise ValueError('Incomplete unsplit dW coverage')
    values = []
    for name, entries in errors.items():
        if [e.get('expert') for e in entries] != list(range(8 * rank, 8 * rank + 8)):
            raise ValueError(f'Rank {rank} {name} expert IDs')
        for e in entries:
            rel, absolute = e['relative_l2'], e['max_abs']
            if (e['nonfinite'] != 0 or not math.isfinite(absolute) or absolute < 0
                    or not math.isfinite(rel) or not 0 <= rel <= limit):
                raise ValueError(f"Rank {rank} {name} expert {e['expert']} rel_l2={rel}, "
                                 f"budget={limit}, max_abs={absolute}, nonfinite={e['nonfinite']}")
            values.append(rel)
    return values


def validate_reverse(rank_report, mode, limit):
    rank = rank_report['rank']
    rev = rank_report.get('reverse_pair', {})
    if rev.get('order') != REVERSE_ORDER or len(rev.get('checks', [])) != 2:
        raise ValueError('Missing F1 F2 B2 B1 check')
    for j, check in enumerate(rev['checks']):
        serial = rank_report['microbatch_checks'][j]
        validate_numeric(check, rank, mode, limit)
        if set(check['output_sha256']) != OUTPUTS:
            raise ValueError('Incomplete reverse hashes')
        fields = ['output_sha256']
        if mode != 'native':
            fields += ['plan_digest', 'physical_slot_counts', 'replica_copies', 'flexbal_receive_counts']
        if any(check[k] != serial[k] for k in fields):
            raise ValueError(f'Reverse replay differs on rank {rank}, frame {j}')


def validate_placement(ranks, meta_path, mode, frame=0):
    """Reconstruct expert-to-rank rows from device slots, before timing and on replay."""
    import numpy as np

    if len(ranks) != 32 or [r['rank'] for r in ranks] != list(range(32)):
        raise ValueError('Expected 32 ordered ranks')
    copies = np.asarray(ranks[0]['replica_copies'])
    if copies.ndim != 2 or copies.shape[0] != 32 or not np.issubdtype(copies.dtype, np.integer):
        raise ValueError('Malformed replica map')
    allocation = np.zeros((256, 32), dtype=np.int64)
    for r in ranks:
        rank = r['rank']
        if not np.array_equal(copies, r['replica_copies']):
            raise ValueError('Ranks disagree on replica map')
        counts = np.asarray(r['physical_slot_counts'])
        if (counts.ndim != 1 or not 8 <= counts.size <= 8 + copies.shape[1]
                or not np.issubdtype(counts.dtype, np.integer) or np.any(counts < 0)):
            raise ValueError(f'Invalid physical counts on rank {rank}')
        allocation[rank * 8:(rank + 1) * 8, rank] = counts[:8]
        for slot, count in enumerate(counts[8:]):
            expert = int(copies[rank, slot])
            if count:
                if not 0 <= expert < 256 or expert // 8 == rank or allocation[expert, rank]:
                    raise ValueError(f'Invalid guest on rank {rank}, slot {slot}')
                allocation[expert, rank] = count
    totals = allocation.sum(0)
    if any(not np.array_equal(r['flexbal_receive_counts'], totals) for r in ranks):
        raise ValueError('Receive counts differ from physical slots')
    with np.load(meta_path) as expected:
        target = expected['allocation_cpu'].reshape(-1, 256, 32)[frame].copy()
        if mode == 'fixed':
            target[:] = 0
            target[np.arange(256), np.arange(256) // 8] = expected['global_counts'].reshape(-1, 256)[frame]
    if not np.array_equal(allocation, target):
        raise ValueError('Device placement differs from CPU model')
