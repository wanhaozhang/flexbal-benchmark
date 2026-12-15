"""Rebuild the small EP64 recipes from raw monitoring counts. No token routes here."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from planner import AVG, E, H, M, R, features, placement, require


def apportion(num, target):
    q, rem = np.divmod(num, 3)
    left = target - q.sum(-1)
    order = np.argsort(-rem, kind="stable", axis=-1)
    plus = np.zeros_like(q)
    np.put_along_axis(plus, order, (np.arange(q.shape[-1]) < left[..., None]).astype(q.dtype), axis=-1)
    return q + plus


def project(raw):
    # Each source group of six becomes four. Scale the 384-expert total by 4/3.
    a, b, c = np.asarray(raw, np.int64).reshape(-1, R, 2, 3).transpose(3, 0, 1, 2)
    num = 2 * np.stack((2 * a + b, b + 2 * c), -1).reshape(-1, R, H)
    budgets = apportion(num.sum(-1), R * AVG)
    v = apportion(num, budgets)
    require(np.array_equal(v.sum(2), budgets) and np.all(budgets.sum(1) == R * AVG), "bad total")
    require(np.all(abs(3 * budgets - num.sum(2)) < 3), "rank rounding error")
    return v.reshape(-1, E)


def read(root):
    rows, hashes = {}, {}
    for f in sorted(root.rglob("rank_*_iter_0.jsonl")):
        data = f.read_bytes()
        require(f.name not in hashes, "duplicate recorder file")
        hashes[f.name] = hashlib.sha256(data).hexdigest()
        for line in data.splitlines():
            j = json.loads(line)
            m = j["metrics"]
            for l, mb, counts in zip(
                m["global_layer_id"], m["microbatch_id"], m["tokens_per_expert"], strict=True
            ):
                key = (j["rank"], j["iteration"], l)
                require(f.name == f"rank_{key[0]}_iter_0.jsonl" and key not in rows and mb == 0, str(key))
                rows[key] = counts
    expected = [(r, i, l) for r in range(0, 512, 64) for i in range(100) for l in range(3, 22)]
    require(sorted(rows) == expected, "need all 8 x 100 x 19 unique observations")
    x = np.asarray([rows[k] for k in expected])
    require(
        x.shape == (15200, 384)
        and x.dtype.kind in "iu"
        and x.min() >= 0
        and np.all(x.sum(1) == 384 * 4096),
        "invalid source counts",
    )
    return hashes, expected, x


def choose(root):
    hashes, keys, x = read(root)
    v = project(x)
    stats = [features(row, placement(row)) for row in v]
    data = {k: np.array([s[k] for s in stats]) for k in stats[0]}
    peak = data["rank_peak"]
    eligible = (data["max_in"] <= H) & (v.max(1) <= M * R) & (peak > 1.15)
    # Marginal rank peak defines the stratum. Within it prefer representative
    # physical work, not the fastest measured runtime. No timing enters selection.
    cases = {}
    for name, target, seed in [("p50", 0.50, 20261215), ("p90", 0.90, 20261217)]:
        lo, mid, hi = np.quantile(peak, [target - 0.025, target, target + 0.025])
        band = eligible & (peak >= lo) & (peak <= hi)
        score = abs(peak - mid) / (hi - lo)
        centers = {}
        for key in (
            "node_peak",
            "expert_peak",
            "moved",
            "replicas",
            "cross_replicas",
            "max_out",
            "hot_slot",
            "max_tiles",
        ):
            a = data[key]
            lower, center, upper = np.quantile(a[band], [0.25, 0.50, 0.75])
            centers[key] = float(center)
            score += abs(a - center) / max(upper - lower, 1 if a.dtype.kind in "iu" else 0.001) / 8
        idx = int(np.where(band, score, np.inf).argmin())
        require(band[idx], "no feasible candidate")
        cases[name] = {
            "key": list(keys[idx]),
            "seed": seed,
            "counts": v[idx].tolist(),
            "percentile": float((peak <= peak[idx]).mean() * 100),
            "candidates": int(band.sum()),
            "band_medians": centers,
            "stats": stats[idx],
        }
    cap = (
        (max(max(np.array(c["counts"]).reshape(R, H).sum(1)) for c in cases.values()) + 255) // 256
    ) * 256
    return {
        "files": hashes,
        "observations": len(keys),
        "eligible": int(eligible.sum()),
        "rank_peak_p50_p90_p99": np.quantile(peak, [0.5, 0.9, 0.99]).tolist(),
        "capacity": int(cap),
        "cases": cases,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("--out", type=Path, help="write a new recipe instead of checking recipes.json")
    args = parser.parse_args()
    result = choose(args.raw)
    text = json.dumps(result, indent=2, default=lambda x: x.item(), allow_nan=False)
    if args.out:
        with args.out.open("x", encoding="utf8") as f:
            f.write(text + "\n")
    else:
        require(
            json.loads(text) == json.loads(Path(__file__).with_name("recipes.json").read_bytes()),
            "recipe mismatch",
        )
    print(result["rank_peak_p50_p90_p99"], "capacity", result["capacity"])
    for name, case in result["cases"].items():
        print(name, case["key"], case["percentile"], case["stats"])
