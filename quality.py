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
