#!/usr/bin/env python3
"""Generate a source-rank hotspot route from an existing frozen EP32 route."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

RANKS = 32
TOPK = 8
EXPERTS = RANKS * TOPK


def validate_route(route: np.ndarray) -> np.ndarray:
    if not isinstance(route, np.ndarray):
        route = np.asarray(route)
    if route.ndim != 3:
        raise ValueError(f"expected a 3-D [32, M, 8] route array, got shape {route.shape}")
    if route.shape[0] != RANKS or route.shape[2] != TOPK:
        raise ValueError(f"expected [32, M, 8], got {route.shape}")
    if route.shape[1] < 1:
        raise ValueError("route must contain at least one token per source rank")
    if route.dtype.kind not in "iu":
        raise ValueError(f"route must have an integer dtype, got {route.dtype}")
    low, high = int(route.min()), int(route.max())
    if low < 0 or high >= EXPERTS:
        raise ValueError(f"expert IDs must be in [0, {EXPERTS - 1}], got range [{low}, {high}]")
    route = np.ascontiguousarray(route, dtype=np.int32)
    if np.any(np.diff(np.sort(route, axis=2), axis=2) <= 0):
        raise ValueError("each token must contain eight distinct expert IDs")
    return route


def validate_hot_experts(hot_experts) -> set[int]:
    hot: set[int] = set()
    for value in hot_experts:
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise ValueError(f"hot experts must be integers, got {value!r}")
        expert = int(value)
        if not 0 <= expert < EXPERTS:
            raise ValueError(f"hot expert {expert} is outside [0, {EXPERTS - 1}]")
        hot.add(expert)
    if not hot:
        raise ValueError("at least one hot expert is required")
    return hot


def load_route(path: Path) -> np.ndarray:
    route = np.load(path, allow_pickle=False)
    if isinstance(route, np.lib.npyio.NpzFile):
        with route:
            keys = list(route.files)
        raise ValueError(f"expected a .npy route array, got archive {path} with keys {keys}")
    return validate_route(route)


def build_hotspot(route: np.ndarray, hot_experts: set[int], seed: int) -> np.ndarray:
    route = validate_route(route)
    hot = sorted(validate_hot_experts(hot_experts))
    rng = np.random.default_rng(seed)
    rows = route.reshape(-1, TOPK)
    mask = np.isin(rows, np.asarray(hot, dtype=np.int32)).any(axis=1)
    if not mask.any():
        raise ValueError("no route row contains any of the requested hot experts")
    hot_rows = rows[mask].copy()
    cold_rows = rows[~mask].copy()
    rng.shuffle(hot_rows, axis=0)
    rng.shuffle(cold_rows, axis=0)
    result = np.concatenate((hot_rows, cold_rows), axis=0).reshape(route.shape)
    if result.dtype != np.int32 or result.shape != route.shape:
        raise AssertionError("hotspot route changed shape or dtype")
    return result


def row_keys(route: np.ndarray) -> np.ndarray:
    """Sorted complete TopK rows, including slot order, for exact multiset checks."""
    rows = np.ascontiguousarray(route.reshape(-1, TOPK), dtype=np.int32)
    return np.sort(rows.view(np.dtype((np.void, rows.dtype.itemsize * TOPK))).ravel())


def report(route: np.ndarray, hot_experts: set[int]) -> dict:
    route = validate_route(route)
    hot = sorted(validate_hot_experts(hot_experts))
    hot_ids = np.asarray(hot, dtype=np.int32)
    matches = np.isin(route, hot_ids)
    hot_rows_by_source = matches.any(axis=2).sum(axis=1, dtype=np.int64)
    hot_entries_by_source = matches.sum(axis=2, dtype=np.int64).sum(axis=1)
    counts = np.stack(
        [np.bincount(rows.reshape(-1), minlength=EXPERTS) for rows in route]
    ).astype(np.int64, copy=False)
    peak = int(hot_rows_by_source.max())
    median = float(np.median(hot_rows_by_source))
    return {
        "ranks": int(route.shape[0]),
        "tokens_per_rank": int(route.shape[1]),
        "topk": int(route.shape[2]),
        "num_experts": EXPERTS,
        "hot_experts": hot,
        "hot_rows_by_source_rank": hot_rows_by_source.tolist(),
        "hot_rows_total": int(hot_rows_by_source.sum()),
        "cold_rows_total": int(hot_rows_by_source.size * route.shape[1] - hot_rows_by_source.sum()),
        "hot_rank_peak": peak,
        "hot_rank_median": median,
        "hot_rank_mean": float(hot_rows_by_source.mean()),
        "hot_rank_peak_over_median": float(peak / max(1.0, median)),
        "hot_expert_entries_by_source_rank": hot_entries_by_source.tolist(),
        "hot_expert_entries_peak": int(hot_entries_by_source.max()),
        "global_expert_histogram": counts.sum(axis=0).tolist(),
    }


def parse_hot_experts(text: str) -> set[int]:
    try:
        values = [int(item) for item in text.split(",") if item.strip()]
    except ValueError as error:
        raise ValueError(f"invalid --hot-experts list: {text!r}") from error
    return validate_hot_experts(values)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--report", type=Path)
    ap.add_argument("--hot-experts", default="0,1,2,3,4,5,6,7")
    ap.add_argument("--seed", type=int, default=20261224)
    args = ap.parse_args()
    hot = parse_hot_experts(args.hot_experts)
    route = load_route(args.input)
    result = build_hotspot(route, hot, args.seed)
    before = np.bincount(route.reshape(-1), minlength=EXPERTS)
    after = np.bincount(result.reshape(-1), minlength=EXPERTS)
    if not np.array_equal(before, after):
        raise AssertionError("global expert histogram changed")
    if not np.array_equal(row_keys(route), row_keys(result)):
        raise AssertionError("complete TopK row multiset changed")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output, result, allow_pickle=False)
    data = report(result, hot)
    data.update(input=str(args.input), output=str(args.output))
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(data, indent=2))


if __name__ == "__main__":
    main()
