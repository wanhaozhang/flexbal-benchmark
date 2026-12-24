#!/usr/bin/env python3
"""Generate a source-rank hotspot route from an existing frozen EP32 route."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np

def load_route(path: Path) -> np.ndarray:
    route = np.load(path, allow_pickle=False)
    if route.ndim == 2:
        route = route[None, ...]
    if route.ndim != 3 or route.shape[0] != 32 or route.shape[2] != 8:
        raise ValueError(f"expected [32, M, 8], got {route.shape}")
    route = np.asarray(route, dtype=np.int32)
    if np.any(np.diff(np.sort(route, axis=2), axis=2) <= 0):
        raise ValueError("each token must contain eight distinct expert IDs")
    return route

def build_hotspot(route: np.ndarray, hot_experts: set[int], seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    rows = route.reshape(-1, route.shape[2]).copy()
    mask = np.isin(rows, np.fromiter(hot_experts, dtype=np.int32)).any(axis=1)
    hot, cold = rows[mask], rows[~mask]
    rng.shuffle(hot, axis=0)
    rng.shuffle(cold, axis=0)
    return np.concatenate((hot, cold), axis=0).reshape(route.shape)

def report(route: np.ndarray, hot_experts: set[int]) -> dict:
    experts = int(route.max()) + 1
    counts = np.zeros((route.shape[0], experts), dtype=np.int64)
    for rank, rows in enumerate(route):
        counts[rank] = np.bincount(rows.reshape(-1), minlength=experts)
    hot = counts[:, sorted(hot_experts)].sum(axis=1)
    return {
        "ranks": int(route.shape[0]), "tokens_per_rank": int(route.shape[1]),
        "topk": int(route.shape[2]), "hot_experts": sorted(hot_experts),
        "hot_rows_by_source_rank": hot.tolist(),
        "hot_rank_peak": int(hot.max()),
        "hot_rank_median": float(np.median(hot)),
        "hot_rank_peak_over_median": float(hot.max() / max(1.0, np.median(hot))),
        "global_expert_histogram": counts.sum(axis=0).tolist(),
    }

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--report", type=Path)
    ap.add_argument("--hot-experts", default="0,1,2,3,4,5,6,7")
    ap.add_argument("--seed", type=int, default=20261224)
    args = ap.parse_args()
    hot = {int(x) for x in args.hot_experts.split(",") if x.strip()}
    route = load_route(args.input)
    result = build_hotspot(route, hot, args.seed)
    if not np.array_equal(np.bincount(route.reshape(-1), minlength=int(route.max()) + 1),
                          np.bincount(result.reshape(-1), minlength=int(result.max()) + 1)):
        raise AssertionError("global expert histogram changed")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output, result)
    data = report(result, hot)
    data.update(input=str(args.input), output=str(args.output))
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(data, indent=2))

if __name__ == "__main__":
    main()
