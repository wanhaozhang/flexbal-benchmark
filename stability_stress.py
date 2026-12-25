#!/usr/bin/env python3
"""Generate EP32 boundary-stress routes for backward 507014 and multi-step stability."""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import routes

RANKS = routes.R
EXPERTS = routes.E
TOPK = routes.K
HOMES_PER_RANK = EXPERTS // RANKS
NODE_RANKS = routes.NODE
TILE_M = 256
DEFAULT_FFN = routes.F
DEFAULT_CORES = 32
DEFAULT_SEED = 20261225
DEFAULT_TAIL_ROWS = 83
DEFAULT_OWNER_RANK = 17
DEFAULT_NON_OWNER_RANK = 18
MODES = ("tail-bidir", "borrow-hotspot", "step-flip")


def validate_tokens(tokens_per_rank: int) -> int:
    if isinstance(tokens_per_rank, bool) or not isinstance(tokens_per_rank, (int, np.integer)):
        raise ValueError(f"tokens_per_rank must be an integer, got {tokens_per_rank!r}")
    m = int(tokens_per_rank)
    if m < 1024 or m % TILE_M != 0:
        raise ValueError(f"tokens_per_rank must be >= 1024 and divisible by {TILE_M}, got {m}")
    return m


def validate_tail_rows(tail_rows: int) -> int:
    if isinstance(tail_rows, bool) or not isinstance(tail_rows, (int, np.integer)):
        raise ValueError(f"tail_rows must be an integer, got {tail_rows!r}")
    t = int(tail_rows)
    if not 1 <= t <= 96:
        raise ValueError(f"tail_rows must be in [1, 96], got {t}")
    return t


def validate_rank(rank: int, name: str) -> int:
    if isinstance(rank, bool) or not isinstance(rank, (int, np.integer)):
        raise ValueError(f"{name} must be an integer, got {rank!r}")
    r = int(rank)
    if not 0 <= r < RANKS:
        raise ValueError(f"{name} must be in [0, {RANKS - 1}], got {r}")
    return r


def validate_route(route: np.ndarray) -> np.ndarray:
    if not isinstance(route, np.ndarray):
        route = np.asarray(route)
    if route.ndim != 3 or route.shape[0] != RANKS or route.shape[2] != TOPK:
        raise ValueError(f"expected [32, M, 8], got shape {route.shape}")
    if route.shape[1] < 1:
        raise ValueError("route must contain at least one token per source rank")
    if route.dtype.kind not in "iu":
        raise ValueError(f"route must have an integer dtype, got {route.dtype}")
    low, high = int(route.min()), int(route.max())
    if low < 0 or high >= EXPERTS:
        raise ValueError(f"expert IDs must be in [0, {EXPERTS - 1}], got [{low}, {high}]")
    route = np.ascontiguousarray(route, dtype=np.int32)
    if np.any(np.diff(np.sort(route, axis=2), axis=2) <= 0):
        raise ValueError("each token must contain eight distinct expert IDs")
    return route


def validate_multistep_route(frames: np.ndarray) -> np.ndarray:
    if not isinstance(frames, np.ndarray):
        frames = np.asarray(frames)
    if frames.ndim != 4 or frames.shape[0] < 2:
        raise ValueError(f"expected [S, 32, M, 8] with S >= 2, got shape {frames.shape}")
    checked = [validate_route(frames[i]) for i in range(frames.shape[0])]
    return np.ascontiguousarray(np.stack(checked, axis=0), dtype=np.int32)


def row_keys(route: np.ndarray) -> np.ndarray:
    rows = np.ascontiguousarray(route.reshape(-1, TOPK), dtype=np.int32)
    return np.sort(rows.view(np.dtype((np.void, rows.dtype.itemsize * TOPK))).ravel())


def _round_up(value: int, align: int) -> int:
    return ((value + align - 1) // align) * align


def wave_groups(cores: int, gmm1_tiles: int, gmm1_budget: int = 2) -> int:
    if cores <= 0 or gmm1_tiles <= 0:
        return 1
    return max(1, (cores * gmm1_budget + gmm1_tiles - 1) // gmm1_tiles)


def _first_owned_tile(lane: int, cores: int, start_block: int) -> int:
    return (lane + cores - start_block) if lane < start_block else (lane - start_block)


def _next_start_block(start_block: int, tiles: int, cores: int) -> int:
    return (start_block + tiles) % cores


@dataclass(frozen=True)
class WavePlan256:
    """Exact CPU mirror of MegaMoeImpl::StagedBackwardWavePlan<256>."""

    rows: int
    n: int
    cores: int
    source_begin: int
    first_tile: int
    chunk_tiles: int = 1

    @property
    def tiles(self) -> int:
        return (self.rows + TILE_M - 1) // TILE_M

    @property
    def groups(self) -> int:
        cols = (self.n + TILE_M - 1) // TILE_M
        return wave_groups(self.cores, cols, 2)

    @property
    def pivot(self) -> int:
        return (self.source_begin // TILE_M) if self.source_begin < self.rows else 0

    @property
    def chunks(self) -> int:
        return (1 + (self.tiles - 1) // self.chunk_tiles) if self.chunk_tiles > 1 else 1

    @property
    def last_chunk_tiles(self) -> int:
        return (self.tiles - (self.chunks - 1) * self.chunk_tiles) if self.chunk_tiles > 1 else 0

    def select_chunk_tiles(self, peer_ends: list[int], ranks_per_node: int = NODE_RANKS) -> int:
        if self.rows <= self.groups * TILE_M:
            return 1
        sources = len(peer_ends)
        stride = ranks_per_node if (0 < ranks_per_node < sources and sources % ranks_per_node == 0) else 1
        begin = 0
        max_rows = 0
        for first in range(0, sources, stride):
            if begin >= self.rows:
                break
            last = first + stride - 1
            end = min(peer_ends[last], self.rows)
            max_rows = max(max_rows, end - begin)
            begin = end
        size = (max_rows + TILE_M - 1) // TILE_M
        return size if size < self.tiles else 1

    def tile_offset(self, visit: int) -> int:
        if self.chunk_tiles == 1:
            return visit
        full = self.last_chunk_tiles * self.chunks
        if visit < full:
            return (visit % self.chunks) * self.chunk_tiles + visit // self.chunks
        visit -= full
        return (visit % (self.chunks - 1)) * self.chunk_tiles + self.last_chunk_tiles + visit // (self.chunks - 1)

    def slice_tiles(self, begin: int) -> int:
        budget = self.groups - (self.first_tile + begin) % self.groups
        return min(self.tiles - begin, budget)

    def for_each_dhp_row(self, lane: int, cols: int, start_block: int) -> list[tuple[int, int, int]]:
        visits: list[tuple[int, int, int]] = []
        begin = 0
        while begin < self.tiles:
            count = self.slice_tiles(begin)
            tasks = count * cols
            task = _first_owned_tile(lane, self.cores, start_block)
            while task < tasks:
                slot = task // cols
                first_col = task % cols
                row = ((self.pivot + self.tile_offset(begin + slot)) % self.tiles) * TILE_M
                extent = min(self.rows - row, TILE_M)
                visits.append((row, extent, first_col))
                task += self.cores
                while task < (slot + 1) * cols:
                    task += self.cores
            start_block = _next_start_block(start_block, tasks, self.cores)
            begin += count
        return visits

    def for_each_dhp_row_with_next(
        self, lane: int, cols: int, start_block: int
    ) -> list[tuple[int, int, int, bool, int, int]]:
        visits: list[tuple[int, int, int, bool, int, int]] = []
        begin = 0
        while begin < self.tiles:
            count = self.slice_tiles(begin)
            tasks = count * cols
            next_start_block = _next_start_block(start_block, tasks, self.cores)
            task = _first_owned_tile(lane, self.cores, start_block)
            while task < tasks:
                slot = task // cols
                first_col = task % cols
                row = ((self.pivot + self.tile_offset(begin + slot)) % self.tiles) * TILE_M
                extent = min(self.rows - row, TILE_M)
                next_task = task + self.cores
                while next_task < (slot + 1) * cols:
                    next_task += self.cores
                has_next = False
                next_row = 0
                next_col = 0
                if next_task < tasks:
                    n_slot = next_task // cols
                    next_col = next_task % cols
                    next_row = ((self.pivot + self.tile_offset(begin + n_slot)) % self.tiles) * TILE_M
                    has_next = True
                elif begin + count < self.tiles:
                    n_count = self.slice_tiles(begin + count)
                    n_task = _first_owned_tile(lane, self.cores, next_start_block)
                    if n_task < n_count * cols:
                        n_slot = n_task // cols
                        next_col = n_task % cols
                        next_row = ((self.pivot + self.tile_offset(begin + count + n_slot)) % self.tiles) * TILE_M
                        has_next = True
                visits.append((row, extent, first_col, has_next, next_row, next_col))
                task = next_task
            start_block = next_start_block
            begin += count
        return visits


def _proportional_slot_sources(source_counts: np.ndarray, alloc: np.ndarray) -> np.ndarray:
    """Exact per-(expert, dest_rank, source_rank) proportional quotas matching routes.traffic."""
    per_slot = np.zeros((EXPERTS, RANKS, RANKS), dtype=np.int64)
    for e in range(EXPERTS):
        remaining = source_counts[:, e].copy()
        total = int(remaining.sum())
        for d in np.flatnonzero(alloc[e]):
            demand = int(alloc[e, d])
            if demand == total:
                take = remaining.copy()
            else:
                take, res = np.divmod(remaining * demand, total)
                extra = demand - int(take.sum())
                if extra:
                    take[np.argsort(-res, kind="stable")[:extra]] += 1
            per_slot[e, d] = take
            remaining -= take
            total -= demand
    return per_slot


def _physical_slots_for_rank(rank: int, alloc: np.ndarray, per_slot: np.ndarray) -> tuple[list[int], list[list[int]]]:
    """Return 16 physical slot row counts and cumulative peer-end tables for one EP32 rank."""
    slot_rows = [0] * (2 * HOMES_PER_RANK)
    slot_peer_ends: list[list[int]] = [[0] * RANKS for _ in range(2 * HOMES_PER_RANK)]
    home_base = rank * HOMES_PER_RANK
    for j in range(HOMES_PER_RANK):
        e = home_base + j
        slot_rows[j] = int(alloc[e, rank])
        slot_peer_ends[j] = np.cumsum(per_slot[e, rank]).tolist()
    guest_idx = HOMES_PER_RANK
    for e in range(EXPERTS):
        if e // HOMES_PER_RANK == rank:
            continue
        rows = int(alloc[e, rank])
        if rows > 0:
            if guest_idx >= 2 * HOMES_PER_RANK:
                raise AssertionError(f"rank {rank} exceeded {HOMES_PER_RANK} guest slots")
            slot_rows[guest_idx] = rows
            slot_peer_ends[guest_idx] = np.cumsum(per_slot[e, rank]).tolist()
            guest_idx += 1
    return slot_rows, slot_peer_ends


def analyze_rank_wave_plan(
    rank: int,
    alloc: np.ndarray,
    per_slot: np.ndarray,
    ffn: int = DEFAULT_FFN,
    cores: int = DEFAULT_CORES,
) -> dict:
    """Simulate ComputeDBTiles WavePlan visit order and tail-write boundaries on one rank."""
    slot_rows, slot_peer_ends = _physical_slots_for_rank(rank, alloc, per_slot)
    has_guests = any(slot_rows[HOMES_PER_RANK:])
    first_expert = HOMES_PER_RANK if has_guests else 0
    order = [(first_expert + v) % (2 * HOMES_PER_RANK) for v in range(2 * HOMES_PER_RANK)]
    cols = (ffn + TILE_M - 1) // TILE_M
    preceding_tiles = 0
    short_tail_slots: list[dict] = []
    cross_expert_holes = 0
    saw_large = False
    pending_hole = False

    for slot in order:
        m = slot_rows[slot]
        if m == 0:
            if saw_large:
                pending_hole = True
            continue
        if pending_hole:
            cross_expert_holes += 1
            pending_hole = False
        if m > TILE_M:
            saw_large = True

        peer_ends = slot_peer_ends[slot]
        self_begin = peer_ends[rank - 1] if rank > 0 else 0
        base_plan = WavePlan256(m, ffn, cores, self_begin, preceding_tiles, 1)
        chunk = base_plan.select_chunk_tiles(peer_ends, NODE_RANKS)
        plan = WavePlan256(m, ffn, cores, self_begin, preceding_tiles, chunk)
        start = (preceding_tiles * cols) % cores
        tail = m % TILE_M
        if 1 <= tail <= 96:
            tail_row = (plan.tiles - 1) * TILE_M
            any_consec_workers: list[int] = []
            final_consec_workers: list[int] = []
            max_db_seq = 0
            for worker in range(cores):
                visits = plan.for_each_dhp_row(worker, cols, start)
                db_writes = sum(1 + (cols - 1 - fc) // cores for _, _, fc in visits)
                max_db_seq = max(max_db_seq, db_writes)
                if any(
                    visits[i][0] == tail_row and visits[i - 1][1] == TILE_M
                    for i in range(1, len(visits))
                ):
                    any_consec_workers.append(worker)
                if len(visits) >= 2 and visits[-1][0] == tail_row and visits[-2][1] == TILE_M:
                    final_consec_workers.append(worker)
            short_tail_slots.append(
                {
                    "physical_slot": slot,
                    "is_guest": slot >= HOMES_PER_RANK,
                    "rows": m,
                    "tail_rows": tail,
                    "tiles": plan.tiles,
                    "chunk_tiles": chunk,
                    "max_db_seq": max_db_seq,
                    "any_full_to_tail_workers": any_consec_workers,
                    "any_full_to_tail_count": len(any_consec_workers),
                    "final_full_to_tail_workers": final_consec_workers,
                    "final_full_to_tail_count": len(final_consec_workers),
                }
            )
        preceding_tiles += plan.tiles

    outgoing = int((alloc[rank * HOMES_PER_RANK : (rank + 1) * HOMES_PER_RANK, :] > 0).sum() - (
        alloc[rank * HOMES_PER_RANK : (rank + 1) * HOMES_PER_RANK, rank] > 0
    ).sum())
    incoming = int(sum(1 for rows in slot_rows[HOMES_PER_RANK:] if rows > 0))
    return {
        "rank": rank,
        "role": "owner_dual" if (outgoing > 0 and incoming > 0) else ("owner" if outgoing > 0 else "non_owner"),
        "outgoing_replicas": outgoing,
        "incoming_replicas": incoming,
        "incoming_rows": [rows for rows in slot_rows[HOMES_PER_RANK:] if rows > 0],
        "empty_home_slots": [j for j in range(HOMES_PER_RANK) if slot_rows[j] == 0],
        "tiny_home_slots": [
            {"slot": j, "rows": slot_rows[j]} for j in range(HOMES_PER_RANK) if 1 <= slot_rows[j] <= 32
        ],
        "home_slot_rows": slot_rows[:HOMES_PER_RANK],
        "cross_expert_deferred_holes": cross_expert_holes,
        "short_tail_slots": short_tail_slots,
    }


def _pack_rank_experts(
    total: int,
    pinned: dict[int, int],
    slot_phase: int,
) -> np.ndarray:
    """Place pinned role counts into 8 rotated home slots and split remaining load evenly."""
    slots = np.zeros(HOMES_PER_RANK, dtype=np.int64)
    used_indices: set[int] = set()
    used_sum = 0
    for logical_slot, count in pinned.items():
        if count < 0:
            raise ValueError(f"negative pinned count {count}")
        phys = (logical_slot + slot_phase) % HOMES_PER_RANK
        slots[phys] = count
        used_indices.add(phys)
        used_sum += count
    rem = total - used_sum
    free = [j for j in range(HOMES_PER_RANK) if j not in used_indices]
    if rem < 0 or not free:
        raise ValueError(f"cannot pack rank total={total} with pinned sum={used_sum}")
    base, extra = divmod(rem, len(free))
    for idx, j in enumerate(free):
        slots[j] = base + (1 if idx < extra else 0)
    assert int(slots.sum()) == total
    return slots


def build_boundary_counts(
    tokens_per_rank: int,
    owner_rank: int = DEFAULT_OWNER_RANK,
    non_owner_rank: int = DEFAULT_NON_OWNER_RANK,
    tail_rows: int = DEFAULT_TAIL_ROWS,
    slot_phase: int = 0,
) -> tuple[np.ndarray, dict]:
    """Construct exact 256-expert counts hitting MoonEP dual/non-owner, short-tail, empty, and tiny boundaries."""
    m = validate_tokens(tokens_per_rank)
    owner_rank = validate_rank(owner_rank, "owner_rank")
    non_owner_rank = validate_rank(non_owner_rank, "non_owner_rank")
    tail_rows = validate_tail_rows(tail_rows)
    if owner_rank == non_owner_rank:
        raise ValueError("owner_rank and non_owner_rank must be distinct")

    avg = m * TOPK
    # Choose donor on the SAME blade as owner_rank so the small (<256) replica lands without cross-node clipping,
    # and sink on a REMOTE blade so owner_rank also exports a cross-node replica.
    blade_base = (owner_rank // NODE_RANKS) * NODE_RANKS
    donor_rank = next(
        blade_base + offset
        for offset in range(NODE_RANKS)
        if (blade_base + offset) not in (owner_rank, non_owner_rank)
    )
    sink_rank = (owner_rank + NODE_RANKS) % RANKS
    if sink_rank in (owner_rank, non_owner_rank, donor_rank):
        sink_rank = (sink_rank + 1) % RANKS

    # Overloaded owner surplus (>15% threshold so MoonEP activates), non-owner deficit, small intra-node donor,
    # and remote sink deficit chosen so routes.moon() flips owner_rank negative and imports small_in from donor_rank.
    surplus = _round_up(int(avg * 0.22), TILE_M)
    non_owner_deficit = _round_up(int(avg * 0.14), TILE_M)
    small_in = 192
    sink_deficit = surplus - non_owner_deficit + small_in
    if sink_deficit <= TILE_M:
        raise AssertionError(f"sink_deficit too small: {sink_deficit}")

    # Short-tail count >= 16*256 + tail_rows at 4K (4179) and 32*256 + tail_rows at 8K (8275),
    # guaranteeing >= 6 M-tiles so workers execute full-tile -> short-tail back-to-back on DB_SEQUENCE.
    tail_full_tiles = max(8, (m // TILE_M))
    short_tail = tail_full_tiles * TILE_M + tail_rows
    # Hot overflow expert must remain the unique argmax on owner_rank during MoonEP export so slot 7 stays untouched.
    owner_hot = surplus + short_tail + 2 * TILE_M
    if owner_hot >= RANKS * m:
        raise ValueError(f"owner_hot={owner_hot} exceeds max per-expert rows {RANKS * m}")

    v = np.zeros(EXPERTS, dtype=np.int64)
    # 1. Bidirectional Owner target (exports to non_owner_rank + remote sink_rank, imports 192-row guest from donor_rank)
    owner_total = avg + surplus
    v[owner_rank * HOMES_PER_RANK : (owner_rank + 1) * HOMES_PER_RANK] = _pack_rank_experts(
        owner_total,
        pinned={0: owner_hot, 4: 17, 5: 0, 6: 0, 7: short_tail},
        slot_phase=slot_phase,
    )
    # 2. Non-Owner guest-receiver target (receives replica from owner_rank; also has short-tail + empty + tiny=1)
    non_owner_total = avg - non_owner_deficit
    v[non_owner_rank * HOMES_PER_RANK : (non_owner_rank + 1) * HOMES_PER_RANK] = _pack_rank_experts(
        non_owner_total,
        pinned={4: 1, 5: 0, 6: 0, 7: short_tail},
        slot_phase=slot_phase,
    )
    # 3. Remote-blade Non-Owner receiver (receives cross-node replica; also has empty + tiny=31)
    sink_total = avg - sink_deficit
    v[sink_rank * HOMES_PER_RANK : (sink_rank + 1) * HOMES_PER_RANK] = _pack_rank_experts(
        sink_total,
        pinned={4: 31, 5: 0, 7: short_tail},
        slot_phase=slot_phase,
    )
    # 4. Intra-node small-replica donor (exports 192-row guest directly onto owner_rank)
    donor_total = avg + small_in
    v[donor_rank * HOMES_PER_RANK : (donor_rank + 1) * HOMES_PER_RANK] = _pack_rank_experts(
        donor_total,
        pinned={0: avg // 4 + small_in},
        slot_phase=slot_phase,
    )
    # 5. Remaining 28 balanced ranks
    for r in range(RANKS):
        if r in (owner_rank, non_owner_rank, sink_rank, donor_rank):
            continue
        v[r * HOMES_PER_RANK : (r + 1) * HOMES_PER_RANK] = avg // HOMES_PER_RANK

    assert int(v.sum()) == RANKS * avg
    assert int(v.max()) <= RANKS * m
    meta = {
        "owner_rank": owner_rank,
        "non_owner_rank": non_owner_rank,
        "sink_rank": sink_rank,
        "donor_rank": donor_rank,
        "slot_phase": slot_phase % HOMES_PER_RANK,
        "short_tail_rows": short_tail,
        "tail_rows": tail_rows,
        "owner_short_tail_expert": owner_rank * HOMES_PER_RANK + ((7 + slot_phase) % HOMES_PER_RANK),
        "non_owner_short_tail_expert": non_owner_rank * HOMES_PER_RANK + ((7 + slot_phase) % HOMES_PER_RANK),
        "owner_hot_expert": owner_rank * HOMES_PER_RANK + ((0 + slot_phase) % HOMES_PER_RANK),
    }
    return v, meta


def _synthesize_route_from_counts(v: np.ndarray, tokens_per_rank: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    c = routes.distribute(v, tokens_per_rank)
    frames = [routes.reconstruct(c[r], rng) for r in range(RANKS)]
    return validate_route(np.stack(frames, axis=0))


def _concentrate_remote_sources(
    route: np.ndarray,
    hot_experts: list[int],
    remote_ranks: list[int],
    seed: int,
) -> np.ndarray:
    """Concentrate full TopK rows containing hot_experts onto remote_ranks while preserving row multiset."""
    route = validate_route(route)
    rng = np.random.default_rng(seed)
    m = route.shape[1]
    rows = route.reshape(-1, TOPK)
    hot_arr = np.asarray(hot_experts, dtype=np.int32)
    mask = np.isin(rows, hot_arr).any(axis=1)
    if not mask.any():
        raise ValueError("no route row contains any requested short-tail expert")
    hot_rows = rows[mask].copy()
    cold_rows = rows[~mask].copy()
    rng.shuffle(hot_rows, axis=0)
    rng.shuffle(cold_rows, axis=0)

    # Order destination source ranks so remote_ranks receive hot_rows first, then the rest evenly.
    other_ranks = [r for r in range(RANKS) if r not in set(remote_ranks)]
    rank_order = remote_ranks + other_ranks
    packed = np.concatenate((hot_rows, cold_rows), axis=0).reshape(RANKS, m, TOPK)
    out = np.empty_like(packed)
    for pos, dst_rank in enumerate(rank_order):
        out[dst_rank] = packed[pos]
    out = validate_route(out)
    if not np.array_equal(row_keys(route), row_keys(out)):
        raise AssertionError("borrow-hotspot changed complete TopK row multiset")
    return out


def build_tail_bidir(
    tokens_per_rank: int,
    seed: int = DEFAULT_SEED,
    owner_rank: int = DEFAULT_OWNER_RANK,
    non_owner_rank: int = DEFAULT_NON_OWNER_RANK,
    tail_rows: int = DEFAULT_TAIL_ROWS,
    slot_phase: int = 0,
) -> tuple[np.ndarray, dict]:
    v, meta = build_boundary_counts(tokens_per_rank, owner_rank, non_owner_rank, tail_rows, slot_phase)
    route = _synthesize_route_from_counts(v, tokens_per_rank, seed)
    return route, meta


def build_borrow_hotspot(
    tokens_per_rank: int,
    seed: int = DEFAULT_SEED,
    owner_rank: int = DEFAULT_OWNER_RANK,
    non_owner_rank: int = DEFAULT_NON_OWNER_RANK,
    tail_rows: int = DEFAULT_TAIL_ROWS,
    slot_phase: int = 0,
) -> tuple[np.ndarray, dict]:
    base_route, meta = build_tail_bidir(tokens_per_rank, seed, owner_rank, non_owner_rank, tail_rows, slot_phase)
    target_blades = {owner_rank // NODE_RANKS, non_owner_rank // NODE_RANKS}
    remote_ranks = [r for r in range(RANKS) if (r // NODE_RANKS) not in target_blades]
    tail_experts = [meta["owner_short_tail_expert"], meta["non_owner_short_tail_expert"]]
    route = _concentrate_remote_sources(base_route, tail_experts, remote_ranks, seed + 17)
    meta["borrow_remote_source_ranks"] = remote_ranks
    meta["borrow_hot_tail_experts"] = tail_experts
    return route, meta


def build_step_flip(
    tokens_per_rank: int,
    steps: int = 8,
    seed: int = DEFAULT_SEED,
    owner_rank: int = DEFAULT_OWNER_RANK,
    non_owner_rank: int = DEFAULT_NON_OWNER_RANK,
    tail_rows: int = DEFAULT_TAIL_ROWS,
) -> tuple[np.ndarray, list[dict]]:
    if isinstance(steps, bool) or not isinstance(steps, (int, np.integer)) or int(steps) < 2:
        raise ValueError(f"steps must be an integer >= 2, got {steps!r}")
    steps = int(steps)
    frames: list[np.ndarray] = []
    metas: list[dict] = []
    for s in range(steps):
        # Alternate Owner <-> Non-Owner on the primary pair every step and rotate slot phases so
        # the exact same physical slot flips hot -> empty -> short-tail -> tiny across steps.
        if s % 2 == 0:
            r_own, r_non = owner_rank, non_owner_rank
        else:
            r_own, r_non = non_owner_rank, owner_rank
        # Mix tail-bidir and borrow-hotspot frames across steps to stress both pipeline reuse and WaitDhpInput.
        if s % 2 == 0:
            frame, meta = build_tail_bidir(tokens_per_rank, seed + s * 101, r_own, r_non, tail_rows, slot_phase=s)
            meta["frame_kind"] = "tail-bidir"
        else:
            frame, meta = build_borrow_hotspot(tokens_per_rank, seed + s * 101, r_own, r_non, tail_rows, slot_phase=s)
            meta["frame_kind"] = "borrow-hotspot"
        meta["step"] = s
        frames.append(frame)
        metas.append(meta)
    return validate_multistep_route(np.stack(frames, axis=0)), metas


def report_frame(route: np.ndarray, meta: dict, ffn: int = DEFAULT_FFN, cores: int = DEFAULT_CORES) -> dict:
    route = validate_route(route)
    m = int(route.shape[1])
    source_counts = routes.count_routes(route, m)
    v = source_counts.sum(axis=0)
    alloc, moon_stats = routes.moon(v, m)
    traffic_mat = routes.traffic(source_counts, alloc)
    per_slot = _proportional_slot_sources(source_counts, alloc)
    owner_wave = analyze_rank_wave_plan(meta["owner_rank"], alloc, per_slot, ffn=ffn, cores=cores)
    non_owner_wave = analyze_rank_wave_plan(meta["non_owner_rank"], alloc, per_slot, ffn=ffn, cores=cores)

    # Measure source concentration on target short-tail experts (especially relevant for borrow-hotspot).
    tail_experts = [meta["owner_short_tail_expert"], meta["non_owner_short_tail_expert"]]
    tail_matches = np.isin(route, np.asarray(tail_experts, dtype=np.int32))
    tail_rows_by_source = tail_matches.any(axis=2).sum(axis=1, dtype=np.int64)
    target_blades = {meta["owner_rank"] // NODE_RANKS, meta["non_owner_rank"] // NODE_RANKS}
    remote_mask = np.asarray([(r // NODE_RANKS) not in target_blades for r in range(RANKS)], dtype=bool)
    remote_tail_rows = int(tail_rows_by_source[remote_mask].sum())
    total_tail_rows = int(tail_rows_by_source.sum())

    return {
        "ranks": RANKS,
        "tokens_per_rank": m,
        "topk": TOPK,
        "num_experts": EXPERTS,
        "meta": meta,
        "load": routes.load_stats(v, m),
        "moon": moon_stats,
        "traffic": routes.matrix_stats(traffic_mat),
        "tiny_experts_le32": int(((v >= 1) & (v <= 32)).sum()),
        "short_tail_source_concentration": {
            "tail_experts": tail_experts,
            "rows_by_source_rank": tail_rows_by_source.tolist(),
            "peak": int(tail_rows_by_source.max()),
            "median": float(np.median(tail_rows_by_source)),
            "peak_over_median": float(tail_rows_by_source.max() / max(1.0, float(np.median(tail_rows_by_source)))),
            "remote_blade_fraction": float(remote_tail_rows / max(1, total_tail_rows)),
        },
        "target_owner": owner_wave,
        "target_non_owner": non_owner_wave,
    }


def report_step_flip(frames: np.ndarray, metas: list[dict], ffn: int = DEFAULT_FFN, cores: int = DEFAULT_CORES) -> dict:
    frames = validate_multistep_route(frames)
    per_step = [report_frame(frames[i], metas[i], ffn=ffn, cores=cores) for i in range(frames.shape[0])]
    # Compute step-to-step transition audit on the primary pair of ranks.
    hot_to_empty = 0
    hot_to_short_tail = 0
    empty_to_short_tail = 0
    role_flips = 0
    tracked_ranks = sorted({metas[0]["owner_rank"], metas[0]["non_owner_rank"]})

    def _slot_rows_map(step_report: dict, r: int) -> list[int]:
        if step_report["target_owner"]["rank"] == r:
            return step_report["target_owner"]["home_slot_rows"]
        return step_report["target_non_owner"]["home_slot_rows"]

    def _role_of(step_report: dict, r: int) -> str:
        return step_report["target_owner"]["role"] if step_report["target_owner"]["rank"] == r else step_report["target_non_owner"]["role"]

    for i in range(len(per_step) - 1):
        a, b = per_step[i], per_step[i + 1]
        for r in tracked_ranks:
            if _role_of(a, r) != _role_of(b, r):
                role_flips += 1
            ra, rb = _slot_rows_map(a, r), _slot_rows_map(b, r)
            for sa, sb in zip(ra, rb):
                is_hot_a = sa >= 4096
                is_empty_a = sa == 0
                is_empty_b = sb == 0
                is_tail_b = (sb > 0) and (1 <= sb % TILE_M <= 96)
                if is_hot_a and is_empty_b:
                    hot_to_empty += 1
                if is_hot_a and is_tail_b:
                    hot_to_short_tail += 1
                if is_empty_a and is_tail_b:
                    empty_to_short_tail += 1

    return {
        "mode": "step-flip",
        "steps": int(frames.shape[0]),
        "ranks": RANKS,
        "tokens_per_rank": int(frames.shape[2]),
        "topk": TOPK,
        "transitions": {
            "tracked_ranks": tracked_ranks,
            "owner_non_owner_role_flips": role_flips,
            "hot_to_empty_slot_flips": hot_to_empty,
            "hot_to_short_tail_slot_flips": hot_to_short_tail,
            "empty_to_short_tail_slot_flips": empty_to_short_tail,
        },
        "frames": per_step,
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Generate EP32 stability-stress routes (507014 & multi-step gradient).")
    ap.add_argument("--mode", choices=MODES, required=True)
    ap.add_argument("--tokens", type=int, default=8192, help="Tokens per rank (4096 or 8192)")
    ap.add_argument("--output", type=Path, required=True, help="Output .npy path")
    ap.add_argument("--report", type=Path, help="Optional JSON audit report path")
    ap.add_argument("--split-frames", type=Path, help="Optional directory to also export step_XX.npy for step-flip")
    ap.add_argument("--steps", type=int, default=8, help="Number of frames for step-flip mode (default: 8)")
    ap.add_argument("--owner-rank", type=int, default=DEFAULT_OWNER_RANK)
    ap.add_argument("--non-owner-rank", type=int, default=DEFAULT_NON_OWNER_RANK)
    ap.add_argument("--tail-rows", type=int, default=DEFAULT_TAIL_ROWS)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = ap.parse_args(argv)

    if args.output.suffix != ".npy":
        raise ValueError(f"--output must end with .npy, got {args.output}")
    if args.split_frames is not None and args.mode != "step-flip":
        raise ValueError("--split-frames is only valid with --mode step-flip")

    if args.mode == "tail-bidir":
        arr, meta = build_tail_bidir(args.tokens, args.seed, args.owner_rank, args.non_owner_rank, args.tail_rows)
        data = report_frame(arr, meta)
        data["mode"] = "tail-bidir"
    elif args.mode == "borrow-hotspot":
        arr, meta = build_borrow_hotspot(args.tokens, args.seed, args.owner_rank, args.non_owner_rank, args.tail_rows)
        data = report_frame(arr, meta)
        data["mode"] = "borrow-hotspot"
    else:
        arr, metas = build_step_flip(
            args.tokens, args.steps, args.seed, args.owner_rank, args.non_owner_rank, args.tail_rows
        )
        data = report_step_flip(arr, metas)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output, arr)
    if args.split_frames is not None:
        args.split_frames.mkdir(parents=True, exist_ok=True)
        for i in range(arr.shape[0]):
            np.save(args.split_frames / f"step_{i:02d}.npy", arr[i])
        data["split_frames_dir"] = str(args.split_frames)

    data["output"] = str(args.output)
    data["seed"] = args.seed
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(data, indent=2))


if __name__ == "__main__":
    main()
