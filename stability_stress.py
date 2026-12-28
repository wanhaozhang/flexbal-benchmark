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
QUANT_EDGE_SIZES = (0, 1, 2, 15, 16, 17, 31, 32, 33, 63, 64, 65, 83, 127, 128, 129, 255, 256, 257, 511, 512, 513)
SPARSE_NOTICE_CAPACITY = 192
DEFAULT_VARBS_4K = (4096, 3072, 2048, 4032, 1024, 4096, 2113, 63, 4096)
DEFAULT_VARBS_8K = (8192, 6144, 4096, 8064, 2048, 8192, 4161, 63, 8192)
MODES = (
    "tail-bidir",
    "borrow-hotspot",
    "step-flip",
    "sparse-combine-burst",
    "all-home-empty-guest",
    "quant-edges",
    "bypass-flap",
    "slot8-cyclic",
    "longrun-cycle",
    "varbs-cycle",
)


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


def _synthesize_route_with_pinned_columns(
    v: np.ndarray,
    tokens_per_rank: int,
    pinned_cols: dict[int, np.ndarray],
    seed: int,
) -> np.ndarray:
    """Build exact per-source counts c[32, 256] honoring pinned expert columns, then reconstruct tokens."""
    m = validate_tokens(tokens_per_rank)
    v = np.asarray(v, dtype=np.int64)
    c = np.zeros((RANKS, EXPERTS), dtype=np.int64)
    pinned_set = set(pinned_cols.keys())
    for e, col in pinned_cols.items():
        arr = np.asarray(col, dtype=np.int64)
        if arr.shape != (RANKS,) or int(arr.sum()) != int(v[e]) or arr.min() < 0 or arr.max() > m:
            raise ValueError(f"invalid pinned column for expert {e}: sum={arr.sum()} expected={v[e]}")
        c[:, e] = arr

    rem_row = np.full(RANKS, m * TOPK, dtype=np.int64) - c.sum(axis=1)
    if rem_row.min() < 0:
        raise ValueError("pinned columns exceed per-source token budget")
    rem_experts = [e for e in range(EXPERTS) if e not in pinned_set and int(v[e]) > 0]
    # Assign largest remaining experts first using capacity-bounded water-filling across rem_row.
    rem_experts.sort(key=lambda e: (-int(v[e]), e))
    for e in rem_experts:
        demand = int(v[e])
        cap = np.minimum(rem_row, m)
        if int(cap.sum()) < demand:
            raise ValueError(f"infeasible margin for expert {e}: demand={demand} > cap_sum={int(cap.sum())}")
        alloc = np.zeros(RANKS, dtype=np.int64)
        left = demand
        while left > 0:
            avail = cap - alloc
            total_avail = int(avail.sum())
            if total_avail < left:
                raise AssertionError("insufficient remaining capacity during margin fill")
            if total_avail == left:
                alloc += avail
                left = 0
                break
            q, rem = np.divmod(avail * left, total_avail)
            q = np.minimum(q, avail)
            alloc += q
            left -= int(q.sum())
            if left > 0:
                order = np.argsort(-rem, kind="stable")
                for r in order:
                    if left == 0:
                        break
                    if alloc[r] < cap[r]:
                        alloc[r] += 1
                        left -= 1
        c[:, e] = alloc
        rem_row -= alloc

    assert int(rem_row.sum()) == 0 and np.all(rem_row == 0)
    assert np.array_equal(c.sum(axis=0), v) and np.all(c.sum(axis=1) == m * TOPK)
    assert c.min() >= 0 and c.max() <= m

    rng = np.random.default_rng(seed)
    frames = [routes.reconstruct(c[r], rng) for r in range(RANKS)]
    return validate_route(np.stack(frames, axis=0))


def _build_threshold_frame(
    tokens_per_rank: int,
    above: bool,
    seed: int,
    hot_rank: int = DEFAULT_OWNER_RANK,
    cool_rank: int = DEFAULT_NON_OWNER_RANK,
) -> tuple[np.ndarray, dict]:
    """Construct exact 1.15x identity-bypass (0 replicas) or +1 minimal-replica threshold frame."""
    m = validate_tokens(tokens_per_rank)
    avg = m * TOPK
    threshold = (avg * 115) // 100
    peak = threshold + (1 if above else 0)
    delta = peak - avg
    v = np.full(EXPERTS, avg // HOMES_PER_RANK, dtype=np.int64)
    # Give hot_rank exact peak load and cool_rank exact offsetting deficit.
    hot_slots = _pack_rank_experts(peak, pinned={0: avg // 4 + delta, 5: 0}, slot_phase=0)
    cool_slots = _pack_rank_experts(avg - delta, pinned={5: 0}, slot_phase=0)
    v[hot_rank * HOMES_PER_RANK : (hot_rank + 1) * HOMES_PER_RANK] = hot_slots
    v[cool_rank * HOMES_PER_RANK : (cool_rank + 1) * HOMES_PER_RANK] = cool_slots
    assert int(v.sum()) == RANKS * avg
    route = _synthesize_route_from_counts(v, m, seed)
    meta = {
        "frame_kind": "threshold-above" if above else "identity-bypass",
        "owner_rank": hot_rank,
        "non_owner_rank": cool_rank,
        "peak_rows": peak,
        "bypass_threshold_rows": threshold,
        "owner_short_tail_expert": hot_rank * HOMES_PER_RANK + 7,
        "non_owner_short_tail_expert": cool_rank * HOMES_PER_RANK + 7,
    }
    return route, meta


def build_sparse_combine_burst(
    tokens_per_rank: int,
    seed: int = DEFAULT_SEED,
    owner_rank: int = DEFAULT_OWNER_RANK,
    non_owner_rank: int = DEFAULT_NON_OWNER_RANK,
    tail_rows: int = DEFAULT_TAIL_ROWS,
) -> tuple[np.ndarray, dict]:
    """Stress sparse 4-QP Forward Combine in-flight flushing (>192), single-peer dX burst, and 32-peer tiles."""
    m = validate_tokens(tokens_per_rank)
    v, meta = build_boundary_counts(m, owner_rank, non_owner_rank, tail_rows, slot_phase=0)
    avg = m * TOPK
    # Choose a cross-node source rank to funnel 100% of two full M-row experts on owner_rank.
    burst_src_rank = (owner_rank + NODE_RANKS) % RANKS
    if burst_src_rank in (owner_rank, non_owner_rank, meta["sink_rank"], meta["donor_rank"]):
        burst_src_rank = next(
            r
            for r in range(RANKS)
            if (r // NODE_RANKS) != (owner_rank // NODE_RANKS)
            and r not in (owner_rank, non_owner_rank, meta["sink_rank"], meta["donor_rank"])
        )
    # Choose a balanced helper rank to host a 32-peer single-tile expert (256 rows = 8/peer)
    # and a 32-peer 1-row-per-peer expert (32 rows = 1/peer) to hammer binary-search peer runs & 8-peer dX window.
    multi_peer_rank = next(
        r
        for r in range(RANKS)
        if r not in (owner_rank, non_owner_rank, meta["sink_rank"], meta["donor_rank"], burst_src_rank)
    )

    # Pin two non-replicated home experts on owner_rank to exact M rows (4096 at 4K, 8192 at 8K),
    # while keeping owner_hot as the unique argmax exported by MoonEP.
    owner_total = int(v[owner_rank * HOMES_PER_RANK : (owner_rank + 1) * HOMES_PER_RANK].sum())
    owner_hot = int(v[meta["owner_hot_expert"]])
    short_tail = int(meta["short_tail_rows"])
    # Ensure burst experts stay strictly below owner_hot after export so MoonEP never splits them.
    v[owner_rank * HOMES_PER_RANK : (owner_rank + 1) * HOMES_PER_RANK] = _pack_rank_experts(
        owner_total,
        pinned={0: owner_hot, 1: m, 2: m, 4: 17, 5: 0, 6: 0, 7: short_tail},
        slot_phase=0,
    )
    burst_experts = [owner_rank * HOMES_PER_RANK + 1, owner_rank * HOMES_PER_RANK + 2]

    # Pin multi_peer_rank: 256-row (8/peer) + 32-row (1/peer) + balanced remainder.
    v[multi_peer_rank * HOMES_PER_RANK : (multi_peer_rank + 1) * HOMES_PER_RANK] = _pack_rank_experts(
        avg,
        pinned={0: RANKS * 8, 1: RANKS},
        slot_phase=0,
    )
    peer32_tile_expert = multi_peer_rank * HOMES_PER_RANK + 0
    peer32_1row_expert = multi_peer_rank * HOMES_PER_RANK + 1

    pinned_cols: dict[int, np.ndarray] = {}
    for e in burst_experts:
        col = np.zeros(RANKS, dtype=np.int64)
        col[burst_src_rank] = m
        pinned_cols[e] = col
    pinned_cols[peer32_tile_expert] = np.full(RANKS, 8, dtype=np.int64)
    pinned_cols[peer32_1row_expert] = np.full(RANKS, 1, dtype=np.int64)

    route = _synthesize_route_with_pinned_columns(v, m, pinned_cols, seed)
    meta.update(
        {
            "frame_kind": "sparse-combine-burst",
            "burst_src_rank": burst_src_rank,
            "burst_exec_rank": owner_rank,
            "burst_experts": burst_experts,
            "multi_peer_rank": multi_peer_rank,
            "peer32_tile_expert": peer32_tile_expert,
            "peer32_1row_expert": peer32_1row_expert,
        }
    )
    return route, meta


def build_all_home_empty_guest(
    tokens_per_rank: int,
    seed: int = DEFAULT_SEED,
    empty_home_rank: int = 20,
    feeder_owner_rank: int = 3,
    multi_split_owner_rank: int = 9,
) -> tuple[np.ndarray, dict]:
    """Stress all-8-home-empty rank, replicated empty home expert (SumTile-from-zero), and 4-way expert split."""
    m = validate_tokens(tokens_per_rank)
    empty_home_rank = validate_rank(empty_home_rank, "empty_home_rank")
    feeder_owner_rank = validate_rank(feeder_owner_rank, "feeder_owner_rank")
    multi_split_owner_rank = validate_rank(multi_split_owner_rank, "multi_split_owner_rank")
    if len({empty_home_rank, feeder_owner_rank, multi_split_owner_rank}) != 3:
        raise ValueError("empty_home_rank, feeder_owner_rank, and multi_split_owner_rank must be distinct")
    if empty_home_rank // NODE_RANKS == feeder_owner_rank // NODE_RANKS:
        raise ValueError("empty_home_rank and feeder_owner_rank must be on different nodes")

    avg = m * TOPK
    # Scale counts linearly with m/4096 so 4K fits inside 78,080 native capacity and 8K scales cleanly.
    scale = m // 4096
    unit = 1024 * scale

    # Choose 1 extra sink for feeder_owner and 4 cross-node sinks for multi_split_owner.
    used = {empty_home_rank, feeder_owner_rank, multi_split_owner_rank}
    feeder_blade = feeder_owner_rank // NODE_RANKS
    split_blade = multi_split_owner_rank // NODE_RANKS
    feeder_extra_sink = next(r for r in range(RANKS) if r not in used and (r // NODE_RANKS) != feeder_blade)
    used.add(feeder_extra_sink)
    split_sinks = [r for r in range(RANKS) if r not in used and (r // NODE_RANKS) != split_blade][:4]
    if len(split_sinks) < 4:
        raise AssertionError("could not find 4 cross-node sinks for multi_split_owner")
    used.update(split_sinks)

    v = np.zeros(EXPERTS, dtype=np.int64)
    # 1. empty_home_rank: ALL 8 home experts strictly 0 (deficit = -avg).
    v[empty_home_rank * HOMES_PER_RANK : (empty_home_rank + 1) * HOMES_PER_RANK] = 0

    # 2. feeder_owner_rank: surplus = avg + 6*unit (total = 70*unit = 71,680 at 4K <= 78,080).
    #    7 experts of 10*unit each + 1 empty -> exporting avg (32*unit) to empty_home_rank completely drains
    #    3 home experts to 0 (replicated_empty_home_experts >= 3) and places 4 cross-node guests on empty_home_rank!
    feeder_extra_def = 6 * unit
    feeder_total = 2 * avg + feeder_extra_def
    feeder_slot = 10 * unit
    v[feeder_owner_rank * HOMES_PER_RANK : (feeder_owner_rank + 1) * HOMES_PER_RANK] = np.array(
        [feeder_slot, feeder_slot, feeder_slot, feeder_slot, feeder_slot, feeder_slot, feeder_slot, 0],
        dtype=np.int64,
    )
    assert int(v[feeder_owner_rank * HOMES_PER_RANK : (feeder_owner_rank + 1) * HOMES_PER_RANK].sum()) == feeder_total
    v[feeder_extra_sink * HOMES_PER_RANK : (feeder_extra_sink + 1) * HOMES_PER_RANK] = _pack_rank_experts(
        avg - feeder_extra_def,
        pinned={5: 0, 6: 17},
        slot_phase=0,
    )

    # 3. multi_split_owner_rank: surplus = 36*unit (total = 68*unit = 69,632 at 4K <= 78,080).
    #    One giant expert of 48*unit exported equally (9*unit each) to 4 cross-node sinks -> 4 remote guests + 12*unit home!
    split_per_sink = 9 * unit
    split_total = avg + 4 * split_per_sink
    giant = 48 * unit
    v[multi_split_owner_rank * HOMES_PER_RANK : (multi_split_owner_rank + 1) * HOMES_PER_RANK] = np.array(
        [giant, 4 * unit, 4 * unit, 4 * unit, 4 * unit, 4 * unit, 0, 0],
        dtype=np.int64,
    )
    assert int(v[multi_split_owner_rank * HOMES_PER_RANK : (multi_split_owner_rank + 1) * HOMES_PER_RANK].sum()) == split_total
    for idx, sink in enumerate(split_sinks):
        v[sink * HOMES_PER_RANK : (sink + 1) * HOMES_PER_RANK] = _pack_rank_experts(
            avg - split_per_sink,
            pinned={4: 1 if idx == 0 else 31, 5: 0},
            slot_phase=0,
        )

    # 4. Remaining ranks balanced.
    for r in range(RANKS):
        if r in used:
            continue
        v[r * HOMES_PER_RANK : (r + 1) * HOMES_PER_RANK] = avg // HOMES_PER_RANK

    assert int(v.sum()) == RANKS * avg
    assert int(v.max()) <= RANKS * m
    route = _synthesize_route_from_counts(v, m, seed)
    meta = {
        "frame_kind": "all-home-empty-guest",
        "empty_home_rank": empty_home_rank,
        "owner_rank": feeder_owner_rank,
        "non_owner_rank": empty_home_rank,
        "multi_split_owner_rank": multi_split_owner_rank,
        "multi_split_expert": multi_split_owner_rank * HOMES_PER_RANK + 0,
        "split_sinks": split_sinks,
        "feeder_extra_sink": feeder_extra_sink,
        "owner_short_tail_expert": feeder_owner_rank * HOMES_PER_RANK + 7,
        "non_owner_short_tail_expert": empty_home_rank * HOMES_PER_RANK + 7,
    }
    return route, meta


def build_quant_edges(
    tokens_per_rank: int,
    seed: int = DEFAULT_SEED,
    owner_rank: int = DEFAULT_OWNER_RANK,
    non_owner_rank: int = DEFAULT_NON_OWNER_RANK,
) -> tuple[np.ndarray, dict]:
    """Pack all 22 MXFP8 col-quant / tile-pad edge row counts + an odd non-32-aligned guest replica."""
    m = validate_tokens(tokens_per_rank)
    owner_rank = validate_rank(owner_rank, "owner_rank")
    non_owner_rank = validate_rank(non_owner_rank, "non_owner_rank")
    if owner_rank == non_owner_rank:
        raise ValueError("owner_rank and non_owner_rank must be distinct")

    avg = m * TOPK
    # Choose an odd, non-32-aligned surplus (>15% avg) so both guest replica and owner remainder are non-32-aligned.
    surplus = _round_up(int(avg * 0.20), TILE_M) + 17
    v = np.zeros(EXPERTS, dtype=np.int64)

    # Owner and non-owner form a cross-node or intra-node non-32-aligned replica pair.
    owner_hot = surplus + 2048 + 33
    v[owner_rank * HOMES_PER_RANK : (owner_rank + 1) * HOMES_PER_RANK] = _pack_rank_experts(
        avg + surplus,
        pinned={0: owner_hot, 4: 17, 5: 0, 6: 31, 7: 83},
        slot_phase=0,
    )
    v[non_owner_rank * HOMES_PER_RANK : (non_owner_rank + 1) * HOMES_PER_RANK] = _pack_rank_experts(
        avg - surplus,
        pinned={4: 1, 5: 0, 6: 33, 7: 65},
        slot_phase=0,
    )

    # Spread all 22 QUANT_EDGE_SIZES across 4 balanced ranks (5-6 pinned edge slots per rank).
    edge_ranks = [r for r in range(RANKS) if r not in (owner_rank, non_owner_rank)][:4]
    chunks = [
        QUANT_EDGE_SIZES[0:6],
        QUANT_EDGE_SIZES[6:12],
        QUANT_EDGE_SIZES[12:17],
        QUANT_EDGE_SIZES[17:22],
    ]
    for r, group in zip(edge_ranks, chunks):
        pinned = {idx: size for idx, size in enumerate(group)}
        v[r * HOMES_PER_RANK : (r + 1) * HOMES_PER_RANK] = _pack_rank_experts(avg, pinned=pinned, slot_phase=0)

    used = {owner_rank, non_owner_rank, *edge_ranks}
    for r in range(RANKS):
        if r in used:
            continue
        v[r * HOMES_PER_RANK : (r + 1) * HOMES_PER_RANK] = avg // HOMES_PER_RANK

    assert int(v.sum()) == RANKS * avg
    assert int(v.max()) <= RANKS * m
    route = _synthesize_route_from_counts(v, m, seed)
    meta = {
        "frame_kind": "quant-edges",
        "owner_rank": owner_rank,
        "non_owner_rank": non_owner_rank,
        "edge_ranks": edge_ranks,
        "expected_edge_sizes": list(QUANT_EDGE_SIZES),
        "odd_guest_surplus": surplus,
        "owner_short_tail_expert": owner_rank * HOMES_PER_RANK + 7,
        "non_owner_short_tail_expert": non_owner_rank * HOMES_PER_RANK + 7,
    }
    return route, meta


def build_bypass_flap(
    tokens_per_rank: int,
    steps: int = 8,
    seed: int = DEFAULT_SEED,
    owner_rank: int = DEFAULT_OWNER_RANK,
    non_owner_rank: int = DEFAULT_NON_OWNER_RANK,
    tail_rows: int = DEFAULT_TAIL_ROWS,
) -> tuple[np.ndarray, list[dict]]:
    """Multi-step state-machine cycle toggling 1.15x identity bypass <-> heavy replicas <-> burst <-> quant edges."""
    if isinstance(steps, bool) or not isinstance(steps, (int, np.integer)) or int(steps) < 2:
        raise ValueError(f"steps must be an integer >= 2, got {steps!r}")
    steps = int(steps)
    frames: list[np.ndarray] = []
    metas: list[dict] = []
    for s in range(steps):
        regime = s % 8
        step_seed = seed + s * 131
        if regime == 0:
            frame, meta = _build_threshold_frame(tokens_per_rank, above=False, seed=step_seed, hot_rank=owner_rank, cool_rank=non_owner_rank)
        elif regime == 1:
            frame, meta = _build_threshold_frame(tokens_per_rank, above=True, seed=step_seed, hot_rank=owner_rank, cool_rank=non_owner_rank)
        elif regime == 2:
            frame, meta = build_all_home_empty_guest(tokens_per_rank, seed=step_seed)
        elif regime == 3:
            frame, meta = build_sparse_combine_burst(tokens_per_rank, seed=step_seed, owner_rank=owner_rank, non_owner_rank=non_owner_rank, tail_rows=tail_rows)
        elif regime == 4:
            frame, meta = _build_threshold_frame(tokens_per_rank, above=False, seed=step_seed, hot_rank=non_owner_rank, cool_rank=owner_rank)
        elif regime == 5:
            frame, meta = build_quant_edges(tokens_per_rank, seed=step_seed, owner_rank=owner_rank, non_owner_rank=non_owner_rank)
        elif regime == 6:
            frame, meta = build_borrow_hotspot(tokens_per_rank, seed=step_seed, owner_rank=owner_rank, non_owner_rank=non_owner_rank, tail_rows=tail_rows, slot_phase=s)
            meta["frame_kind"] = "borrow-hotspot"
        else:
            frame, meta = build_tail_bidir(tokens_per_rank, seed=step_seed, owner_rank=non_owner_rank, non_owner_rank=owner_rank, tail_rows=tail_rows, slot_phase=s)
            meta["frame_kind"] = "tail-bidir"
        meta["step"] = s
        frames.append(frame)
        metas.append(meta)
    return validate_multistep_route(np.stack(frames, axis=0)), metas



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


def build_slot8_cyclic(
    tokens_per_rank: int,
    seed: int = DEFAULT_SEED,
) -> tuple[np.ndarray, dict]:
    """Saturate all 8/8 guest replica slots on rank 4 while forming a 4-node cross-node cyclic ring."""
    m = validate_tokens(tokens_per_rank)
    avg = m * TOPK
    scale = m // 4096
    unit = 1024 * scale

    v = np.zeros(EXPERTS, dtype=np.int64)
    # 4-node directed ring sinks:
    #   Iter 1: Node0(rank 0, +26u) -> Node1(rank 8, -32u)
    #   Iter 2: Node1(rank 9, +24u) -> Node2(rank 16, -32u)
    #   Iter 3: Node2(rank 17, +22u) -> Node3(rank 24, -32u)
    #   Iter 4: Node3(rank 25, +3u, 8 equal experts of 4480*scale) -> Node0(rank 4, -31u) => exact 8/8 guest slots!
    v[8 * HOMES_PER_RANK : 9 * HOMES_PER_RANK] = 0
    v[16 * HOMES_PER_RANK : 17 * HOMES_PER_RANK] = 0
    v[24 * HOMES_PER_RANK : 25 * HOMES_PER_RANK] = 0
    v[4 * HOMES_PER_RANK : 5 * HOMES_PER_RANK] = np.array([unit, 0, 0, 0, 0, 0, 0, 0], dtype=np.int64)

    v[0 * HOMES_PER_RANK : 1 * HOMES_PER_RANK] = np.array(
        [26 * unit, 8 * unit, 6 * unit, 6 * unit, 6 * unit, 6 * unit, 0, 0], dtype=np.int64
    )
    v[9 * HOMES_PER_RANK : 10 * HOMES_PER_RANK] = np.array(
        [24 * unit, 8 * unit, 6 * unit, 6 * unit, 6 * unit, 6 * unit, 0, 0], dtype=np.int64
    )
    v[17 * HOMES_PER_RANK : 18 * HOMES_PER_RANK] = np.array(
        [22 * unit, 8 * unit, 6 * unit, 6 * unit, 6 * unit, 6 * unit, 0, 0], dtype=np.int64
    )
    v[25 * HOMES_PER_RANK : 26 * HOMES_PER_RANK] = np.full(HOMES_PER_RANK, (35 * unit) // HOMES_PER_RANK, dtype=np.int64)

    # Remaining 24 ranks absorb +52u with each surplus strictly < +3u so Iters 1..4 execute deterministically first,
    # then turn ring owners (0, 9, 17, 25) and helpers into a high-fanout dual-role mesh.
    used = {0, 4, 8, 9, 16, 17, 24, 25}
    rem_ranks = [r for r in range(RANKS) if r not in used]
    for idx, r in enumerate(rem_ranks):
        if idx < 20:
            tot = avg + (5 * unit) // 2
        elif idx == 20:
            tot = avg + 2 * unit
        else:
            tot = avg
        base, extra = divmod(tot, HOMES_PER_RANK)
        v[r * HOMES_PER_RANK : (r + 1) * HOMES_PER_RANK] = np.array(
            [base + (1 if j < extra else 0) for j in range(HOMES_PER_RANK)], dtype=np.int64
        )

    assert int(v.sum()) == RANKS * avg
    assert int(v.max()) <= RANKS * m
    route = _synthesize_route_from_counts(v, m, seed)
    meta = {
        "frame_kind": "slot8-cyclic",
        "saturated_guest_rank": 4,
        "owner_rank": 25,
        "non_owner_rank": 4,
        "ring_owners": [0, 9, 17, 25],
        "ring_sinks": [8, 16, 24, 4],
        "owner_short_tail_expert": 25 * HOMES_PER_RANK + 7,
        "non_owner_short_tail_expert": 4 * HOMES_PER_RANK + 0,
    }
    return route, meta


def build_straggler_jitter_schedule(
    total_steps: int,
    interval: int = 25,
    seed: int = DEFAULT_SEED,
    min_delay_ms: float = 0.5,
    max_delay_ms: float = 8.0,
) -> list[dict]:
    """Generate a deterministic asymmetric slow-rank jitter schedule for S1.4 and S5.1."""
    if total_steps < 1 or interval < 1:
        raise ValueError("total_steps and interval must be >= 1")
    rng = np.random.default_rng(seed + 7919)
    schedule: list[dict] = []
    for step in range(0, total_steps, interval):
        nodes = rng.choice(RANKS // NODE_RANKS, size=2, replace=False)
        ranks = sorted(int(n * NODE_RANKS + rng.integers(0, NODE_RANKS)) for n in nodes)
        delays = [round(float(rng.uniform(min_delay_ms, max_delay_ms)), 2) for _ in ranks]
        phase = "forward" if (step // interval) % 2 == 0 else "backward"
        schedule.append(
            {
                "step": int(step),
                "phase": phase,
                "slow_ranks": ranks,
                "delay_ms": delays,
            }
        )
    return schedule


def build_longrun_cycle(
    tokens_per_rank: int,
    steps: int = 10,
    seed: int = DEFAULT_SEED,
    owner_rank: int = DEFAULT_OWNER_RANK,
    non_owner_rank: int = DEFAULT_NON_OWNER_RANK,
    tail_rows: int = DEFAULT_TAIL_ROWS,
) -> tuple[np.ndarray, list[dict]]:
    """10-step full-spectrum endurance cycle covering every boundary regime plus slot8-cyclic and bypass."""
    if isinstance(steps, bool) or not isinstance(steps, (int, np.integer)) or int(steps) < 2:
        raise ValueError(f"steps must be an integer >= 2, got {steps!r}")
    steps = int(steps)
    frames: list[np.ndarray] = []
    metas: list[dict] = []
    for s in range(steps):
        regime = s % 10
        step_seed = seed + s * 173
        if regime == 0:
            frame, meta = build_tail_bidir(tokens_per_rank, step_seed, owner_rank, non_owner_rank, tail_rows, slot_phase=s)
            meta["frame_kind"] = "tail-bidir"
        elif regime == 1:
            frame, meta = build_borrow_hotspot(tokens_per_rank, step_seed, owner_rank, non_owner_rank, tail_rows, slot_phase=s)
            meta["frame_kind"] = "borrow-hotspot"
        elif regime == 2:
            frame, meta = build_sparse_combine_burst(tokens_per_rank, step_seed, owner_rank, non_owner_rank, tail_rows)
        elif regime == 3:
            frame, meta = build_all_home_empty_guest(tokens_per_rank, step_seed)
        elif regime == 4:
            frame, meta = build_quant_edges(tokens_per_rank, step_seed, owner_rank, non_owner_rank)
        elif regime == 5:
            frame, meta = build_slot8_cyclic(tokens_per_rank, step_seed)
        elif regime == 6:
            frame, meta = _build_threshold_frame(tokens_per_rank, above=False, seed=step_seed, hot_rank=owner_rank, cool_rank=non_owner_rank)
        elif regime == 7:
            frame, meta = _build_threshold_frame(tokens_per_rank, above=True, seed=step_seed, hot_rank=non_owner_rank, cool_rank=owner_rank)
        elif regime == 8:
            frame, meta = build_borrow_hotspot(tokens_per_rank, step_seed, non_owner_rank, owner_rank, tail_rows, slot_phase=s)
            meta["frame_kind"] = "borrow-hotspot-flipped"
        else:
            frame, meta = build_tail_bidir(tokens_per_rank, step_seed, non_owner_rank, owner_rank, tail_rows, slot_phase=s)
            meta["frame_kind"] = "tail-bidir-flipped"
        meta["step"] = s
        frames.append(frame)
        metas.append(meta)
    return validate_multistep_route(np.stack(frames, axis=0)), metas


def build_varbs_cycle(
    tokens_per_rank: int,
    bs_sequence: tuple[int, ...] | list[int] | None = None,
    seed: int = DEFAULT_SEED,
    owner_rank: int = DEFAULT_OWNER_RANK,
    non_owner_rank: int = DEFAULT_NON_OWNER_RANK,
) -> tuple[list[np.ndarray], list[dict]]:
    """Generate a deterministic variable-BS route sequence jumping across max_tokens, aligned, and non-64-aligned M."""
    max_m = validate_tokens(tokens_per_rank)
    owner_rank = validate_rank(owner_rank, "owner_rank")
    non_owner_rank = validate_rank(non_owner_rank, "non_owner_rank")
    if owner_rank == non_owner_rank:
        raise ValueError("owner_rank and non_owner_rank must be distinct")

    if bs_sequence is None:
        seq = list(DEFAULT_VARBS_4K if max_m == 4096 else DEFAULT_VARBS_8K)
        seq = [min(x, max_m) for x in seq]
    else:
        seq = [int(x) for x in bs_sequence]
        if len(seq) < 2 or any(x < 1 or x > max_m for x in seq):
            raise ValueError(f"bs_sequence must have >=2 entries in [1, {max_m}], got {seq}")

    frames: list[np.ndarray] = []
    metas: list[dict] = []
    for idx, bm in enumerate(seq):
        avg = bm * TOPK
        # Alternate active MoonEP imbalance (>1.15x) and balanced/bypass across variable sizes.
        active = (idx % 3) != 1
        v = np.full(EXPERTS, avg // HOMES_PER_RANK, dtype=np.int64)
        rem_per_rank = avg % HOMES_PER_RANK
        if rem_per_rank:
            for r in range(RANKS):
                v[r * HOMES_PER_RANK : r * HOMES_PER_RANK + rem_per_rank] += 1
        if active:
            # Push hot_rank strictly above 1.15x avg (at least +20% or +2 rows) and pull from cool_rank.
            hot = owner_rank if idx % 2 == 0 else non_owner_rank
            cool = non_owner_rank if idx % 2 == 0 else owner_rank
            delta = max((avg * 20) // 100, (avg * 15) // 100 + 2)
            max_take = int(v[cool * HOMES_PER_RANK : (cool + 1) * HOMES_PER_RANK].sum())
            delta = min(delta, max_take, RANKS * bm - int(v[hot * HOMES_PER_RANK]))
            v[hot * HOMES_PER_RANK] += delta
            left = delta
            for j in range(HOMES_PER_RANK):
                take = min(int(v[cool * HOMES_PER_RANK + j]), left)
                v[cool * HOMES_PER_RANK + j] -= take
                left -= take
            assert left == 0
        assert int(v.sum()) == RANKS * avg and int(v.max()) <= RANKS * bm
        route = _synthesize_route_from_counts(v, bm, seed + idx * 197)
        frames.append(route)
        metas.append(
            {
                "frame_kind": "varbs-active" if active else "varbs-bypass",
                "step": idx,
                "max_tokens_per_rank": max_m,
                "tokens_per_rank": bm,
                "is_full_batch": bm == max_m,
                "is_64_aligned": (bm % 64) == 0,
                "owner_rank": owner_rank,
                "non_owner_rank": non_owner_rank,
                "owner_short_tail_expert": owner_rank * HOMES_PER_RANK + 7,
                "non_owner_short_tail_expert": non_owner_rank * HOMES_PER_RANK + 7,
            }
        )
    return frames, metas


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

    # Extended boundary audits covering sparse combine flushing, all-empty home ranks,
    # replicated-empty-home SumTile-from-zero, multi-way expert splits, and MXFP8 col-quant edges.
    home_ranks = np.arange(EXPERTS) // HOMES_PER_RANK
    home_alloc = alloc[np.arange(EXPERTS), home_ranks]
    guest_alloc = alloc.copy()
    guest_alloc[np.arange(EXPERTS), home_ranks] = 0
    home_rank_totals = home_alloc.reshape(RANKS, HOMES_PER_RANK).sum(axis=1)
    guest_slot_counts = (guest_alloc > 0).sum(axis=0)
    all_home_empty_ranks = [int(r) for r in np.flatnonzero(home_rank_totals == 0)]
    replicated_empty_home_experts = [
        int(e) for e in range(EXPERTS) if home_alloc[e] == 0 and int(guest_alloc[e].sum()) > 0
    ]
    split_per_expert = (guest_alloc > 0).sum(axis=1)
    node_edges = np.zeros((RANKS // NODE_RANKS, RANKS // NODE_RANKS), dtype=np.int64)
    for e in range(EXPERTS):
        src_node = (e // HOMES_PER_RANK) // NODE_RANKS
        for d in np.flatnonzero(guest_alloc[e]):
            dst_node = int(d) // NODE_RANKS
            if src_node != dst_node:
                node_edges[src_node, dst_node] += 1
    has_4node_cross_cycle = bool(
        node_edges[0, 1] > 0 and node_edges[1, 2] > 0 and node_edges[2, 3] > 0 and node_edges[3, 0] > 0
    )

    # Sparse forward combine & backward dX peer-span audit on every physical (expert, dest) slot.
    max_single_peer_slot_rows = int(per_slot.max())
    # Estimate mid-wave flushUrmaCombine triggers under sparse4 (64 rows/worker/tile vs noticeCapacity=192):
    # a single-peer slot of R rows executes ceil(R / 256) tiles, flushing every floor(192 / 64) = 3 tiles.
    max_single_peer_tiles = (max_single_peer_slot_rows + TILE_M - 1) // TILE_M
    est_midwave_flushes = max(0, (max_single_peer_tiles - 1) // (SPARSE_NOTICE_CAPACITY // (TILE_M // 4)))
    max_distinct_peers_in_one_tile = 0
    one_row_per_peer_slots = 0
    for e in range(EXPERTS):
        for d in np.flatnonzero(alloc[e]):
            slot_peers = per_slot[e, d]
            nz = slot_peers[slot_peers > 0]
            if int(alloc[e, d]) <= TILE_M and len(nz) > max_distinct_peers_in_one_tile:
                max_distinct_peers_in_one_tile = int(len(nz))
            if len(nz) == RANKS and int(nz.max()) == 1:
                one_row_per_peer_slots += 1

    present_slot_sizes = set(int(x) for x in alloc.ravel())
    covered_quant_edges = [s for s in QUANT_EDGE_SIZES if s in present_slot_sizes]
    non_32_aligned_guest_slots = int(((guest_alloc > 0) & ((guest_alloc % 32) != 0)).sum())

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
        "sparse_combine_audit": {
            "max_single_peer_slot_rows": max_single_peer_slot_rows,
            "estimated_midwave_flushes_on_peak_slot": est_midwave_flushes,
            "max_distinct_peers_in_one_tile": max_distinct_peers_in_one_tile,
            "one_row_per_peer_slots": one_row_per_peer_slots,
        },
        "extreme_topology_audit": {
            "all_home_empty_ranks": all_home_empty_ranks,
            "max_guest_slots": int(guest_slot_counts.max()),
            "full_8_guest_slot_ranks": [int(r) for r in np.flatnonzero(guest_slot_counts == HOMES_PER_RANK)],
            "max_guest_slots_on_empty_home_rank": max((int(guest_slot_counts[r]) for r in all_home_empty_ranks), default=0),
            "replicated_empty_home_experts": replicated_empty_home_experts,
            "max_split_per_expert": int(split_per_expert.max()),
            "cross_node_edge_matrix": node_edges.tolist(),
            "has_4node_cross_cycle": has_4node_cross_cycle,
        },
        "quant_edge_audit": {
            "covered_edge_sizes": covered_quant_edges,
            "covered_count": len(covered_quant_edges),
            "total_edge_sizes": len(QUANT_EDGE_SIZES),
            "non_32_aligned_guest_slots": non_32_aligned_guest_slots,
        },
        "target_owner": owner_wave,
        "target_non_owner": non_owner_wave,
    }


def report_bypass_flap(frames: np.ndarray, metas: list[dict], ffn: int = DEFAULT_FFN, cores: int = DEFAULT_CORES) -> dict:
    frames = validate_multistep_route(frames)
    per_step = [report_frame(frames[i], metas[i], ffn=ffn, cores=cores) for i in range(frames.shape[0])]
    bypass_to_active = 0
    active_to_bypass = 0
    for i in range(len(per_step) - 1):
        a_active = per_step[i]["moon"]["replicas"] > 0
        b_active = per_step[i + 1]["moon"]["replicas"] > 0
        if not a_active and b_active:
            bypass_to_active += 1
        elif a_active and not b_active:
            active_to_bypass += 1
    return {
        "mode": "bypass-flap",
        "steps": int(frames.shape[0]),
        "ranks": RANKS,
        "tokens_per_rank": int(frames.shape[2]),
        "topk": TOPK,
        "regimes": [m.get("frame_kind", "unknown") for m in metas],
        "transitions": {
            "bypass_to_active_flips": bypass_to_active,
            "active_to_bypass_flips": active_to_bypass,
            "identity_bypass_steps": sum(1 for r in per_step if r["moon"]["replicas"] == 0),
            "active_replica_steps": sum(1 for r in per_step if r["moon"]["replicas"] > 0),
        },
        "frames": per_step,
    }


def report_longrun_cycle(
    frames: np.ndarray,
    metas: list[dict],
    seed: int = DEFAULT_SEED,
    ffn: int = DEFAULT_FFN,
    cores: int = DEFAULT_CORES,
) -> dict:
    frames = validate_multistep_route(frames)
    per_step = [report_frame(frames[i], metas[i], ffn=ffn, cores=cores) for i in range(frames.shape[0])]
    return {
        "mode": "longrun-cycle",
        "steps": int(frames.shape[0]),
        "ranks": RANKS,
        "tokens_per_rank": int(frames.shape[2]),
        "topk": TOPK,
        "regimes": [m.get("frame_kind", "unknown") for m in metas],
        "summary": {
            "identity_bypass_steps": sum(1 for r in per_step if r["moon"]["replicas"] == 0),
            "active_replica_steps": sum(1 for r in per_step if r["moon"]["replicas"] > 0),
            "max_guest_slots_seen": max(r["extreme_topology_audit"]["max_guest_slots"] for r in per_step),
            "has_4node_cross_cycle_step": any(r["extreme_topology_audit"]["has_4node_cross_cycle"] for r in per_step),
            "max_moon_plan_peak": max(r["moon"]["plan_peak"] for r in per_step),
        },
        "straggler_jitter_schedule_1000": build_straggler_jitter_schedule(1000, interval=25, seed=seed),
        "frames": per_step,
    }


def report_varbs_cycle(
    frames: list[np.ndarray],
    metas: list[dict],
    ffn: int = DEFAULT_FFN,
    cores: int = DEFAULT_CORES,
) -> dict:
    per_step = [report_frame(frames[i], metas[i], ffn=ffn, cores=cores) for i in range(len(frames))]
    bs_list = [int(f.shape[1]) for f in frames]
    return {
        "mode": "varbs-cycle",
        "steps": len(frames),
        "ranks": RANKS,
        "max_tokens_per_rank": int(metas[0]["max_tokens_per_rank"]),
        "bs_sequence": bs_list,
        "topk": TOPK,
        "summary": {
            "full_batch_steps": sum(1 for m in metas if m["is_full_batch"]),
            "partial_batch_steps": sum(1 for m in metas if not m["is_full_batch"]),
            "non_64_aligned_steps": sum(1 for m in metas if not m["is_64_aligned"]),
            "active_replica_steps": sum(1 for r in per_step if r["moon"]["replicas"] > 0),
            "identity_bypass_steps": sum(1 for r in per_step if r["moon"]["replicas"] == 0),
        },
        "frames": per_step,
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
    ap.add_argument("--output", type=Path, required=True, help="Output .npy path (or .npz for varbs-cycle)")
    ap.add_argument("--report", type=Path, help="Optional JSON audit report path")
    ap.add_argument("--split-frames", type=Path, help="Optional directory to also export step_XX.npy for multi-step modes")
    ap.add_argument("--steps", type=int, default=8, help="Number of frames for step-flip/bypass-flap/longrun-cycle (default: 8; longrun-cycle defaults to 10 if omitted via API)")
    ap.add_argument("--bs-list", type=str, help="Comma-separated variable BS list for varbs-cycle (e.g. 4096,3072,2048,2113,63,4096)")
    ap.add_argument("--owner-rank", type=int, default=DEFAULT_OWNER_RANK)
    ap.add_argument("--non-owner-rank", type=int, default=DEFAULT_NON_OWNER_RANK)
    ap.add_argument("--tail-rows", type=int, default=DEFAULT_TAIL_ROWS)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = ap.parse_args(argv)

    if args.mode == "varbs-cycle":
        if args.output.suffix != ".npz":
            raise ValueError(f"--output must end with .npz for varbs-cycle, got {args.output}")
    else:
        if args.output.suffix != ".npy":
            raise ValueError(f"--output must end with .npy, got {args.output}")
    if args.split_frames is not None and args.mode not in ("step-flip", "bypass-flap", "longrun-cycle", "varbs-cycle"):
        raise ValueError("--split-frames is only valid with multi-step modes (step-flip, bypass-flap, longrun-cycle, varbs-cycle)")

    if args.mode == "varbs-cycle":
        bs_seq = [int(x.strip()) for x in args.bs_list.split(",") if x.strip()] if args.bs_list else None
        frame_list, metas = build_varbs_cycle(args.tokens, bs_seq, args.seed, args.owner_rank, args.non_owner_rank)
        data = report_varbs_cycle(frame_list, metas)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        np.savez(args.output, **{f"step_{i:02d}": f for i, f in enumerate(frame_list)})
        if args.split_frames is not None:
            args.split_frames.mkdir(parents=True, exist_ok=True)
            manifest = []
            for i, f in enumerate(frame_list):
                fname = f"step_{i:02d}_m{f.shape[1]}.npy"
                np.save(args.split_frames / fname, f)
                manifest.append({"step": i, "tokens_per_rank": int(f.shape[1]), "file": fname, "frame_kind": metas[i]["frame_kind"]})
            (args.split_frames / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
            data["split_frames_dir"] = str(args.split_frames)
        data["output"] = str(args.output)
        data["seed"] = args.seed
        if args.report:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            args.report.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(data, indent=2))
        return

    if args.mode == "tail-bidir":
        arr, meta = build_tail_bidir(args.tokens, args.seed, args.owner_rank, args.non_owner_rank, args.tail_rows)
        data = report_frame(arr, meta)
        data["mode"] = "tail-bidir"
    elif args.mode == "borrow-hotspot":
        arr, meta = build_borrow_hotspot(args.tokens, args.seed, args.owner_rank, args.non_owner_rank, args.tail_rows)
        data = report_frame(arr, meta)
        data["mode"] = "borrow-hotspot"
    elif args.mode == "sparse-combine-burst":
        arr, meta = build_sparse_combine_burst(
            args.tokens, args.seed, args.owner_rank, args.non_owner_rank, args.tail_rows
        )
        data = report_frame(arr, meta)
        data["mode"] = "sparse-combine-burst"
    elif args.mode == "all-home-empty-guest":
        arr, meta = build_all_home_empty_guest(args.tokens, args.seed)
        data = report_frame(arr, meta)
        data["mode"] = "all-home-empty-guest"
    elif args.mode == "quant-edges":
        arr, meta = build_quant_edges(args.tokens, args.seed, args.owner_rank, args.non_owner_rank)
        data = report_frame(arr, meta)
        data["mode"] = "quant-edges"
    elif args.mode == "slot8-cyclic":
        arr, meta = build_slot8_cyclic(args.tokens, args.seed)
        data = report_frame(arr, meta)
        data["mode"] = "slot8-cyclic"
    elif args.mode == "bypass-flap":
        arr, metas = build_bypass_flap(
            args.tokens, args.steps, args.seed, args.owner_rank, args.non_owner_rank, args.tail_rows
        )
        data = report_bypass_flap(arr, metas)
    elif args.mode == "longrun-cycle":
        arr, metas = build_longrun_cycle(
            args.tokens, args.steps, args.seed, args.owner_rank, args.non_owner_rank, args.tail_rows
        )
        data = report_longrun_cycle(arr, metas, seed=args.seed)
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
