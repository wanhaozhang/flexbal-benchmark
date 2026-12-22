"""Optional offline fit from the two internal exports. Never copies the exports."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from build_case import role_codes, routes


def observations(cards, api):
    with cards.open(encoding="utf-8-sig", newline="") as f:
        rows = sorted(csv.DictReader(f), key=lambda r: int(r["global_rank"]))
    if len(rows) != 256:
        raise ValueError("Need all 256 role rows")
    codes = []
    for i, row in enumerate(rows):
        g, r = divmod(i, 32)
        guest = int(row["replica_count"])
        if (int(row["global_rank"]), int(row["ep_group"]), int(row["ep_rank"])) != (i, g, r) or not (
                0 <= guest <= 8 and row["has_owner"] in ("Y", "N")):
            raise ValueError(f"Invalid card row {i}")
        codes.append(2 * guest + int(row["has_owner"] == "Y"))
    codes = np.array(codes).reshape(8, 32)
    hist = np.stack([np.bincount(c, minlength=18) for c in codes])
    distance = np.abs(hist[:, None] - hist).sum((1, 2))
    group = int(distance.argmin())
    snapshots = json.loads(api.read_bytes())["moe"]["groups"][str(group)]["step_snapshots"]
    profiles, cold, rank_hints = [], [], []
    for step in ("10", "20"):
        s = snapshots[step]
        h = np.asarray(s["rank_view"]["heatmap"]["rows"], dtype=float)
        if h.shape != (19, 32) or not np.isfinite(h).all() or h.min() < 0:
            raise ValueError("Expected 19 displayed layer rows by 32 ranks")
        # Treat heatmap values as a proxy for within-rank expert peaks, never rank totals.
        profiles.append(np.median(np.sort(h, axis=1), axis=0))
        cold.append(s["dead_expert_pct"])
        ranks = sorted(s["rank_view"]["ranks"], key=lambda r: r["ep_slot"])
        if [r["ep_slot"] for r in ranks] != list(range(32)):
            raise ValueError("Incomplete EP ranks")
        loads = np.array([r["tokens_k"] for r in ranks])
        rank_hints.append(loads / loads.mean())
    return dict(group=group, distances=distance.tolist(), all_roles=codes.tolist(),
                rank_hint=np.mean(rank_hints, axis=0).round(7).tolist(),
                peak_prior=np.mean(profiles, axis=0).round(5).tolist(), cold_pct=cold)


def draw(rng, peak):
    # Keep eight experts per home. Fill the other seven with a capped lognormal
    # prior, then use largest remainders to conserve exactly 1,048,576 routes.
    tail = rng.lognormal(0, 1.35, (32, 7))
    budget = 1048576 - peak.sum()
    for _ in range(40):
        tail = np.minimum(tail * (budget / tail.sum()), peak[:, None])
        if tail.sum() > budget - 0.01:
            break
    else:
        raise ValueError("Infeasible peak profile")
    real = np.column_stack([peak, tail])
    v = np.floor(real).astype(np.int64)
    idx = np.argsort(-(real - v).ravel(), kind="stable")
    v.ravel()[idx[:1048576 - v.sum()]] += 1
    return v


def fit(obs):
    target = np.asarray(obs["all_roles"][obs["group"]])
    peak = np.rint(np.asarray(obs["peak_prior"]) * 4096).astype(np.int64)
    rng = np.random.default_rng(22)
    matches = []
    for i in range(32768):
        v = draw(rng, peak)
        got = role_codes(routes.moon(v.ravel(), 4096)[0])
        if not np.array_equal(np.sort(got), np.sort(target)):
            continue
        # Match observed rank roles. Re-evaluate node-dependent retention after mapping.
        # Within a role, use the ordering of nearby aggregated traffic, not physical rank ID.
        order = np.lexsort((obs["rank_hint"], target))
        permutation = np.lexsort((v.sum(1), got))[np.argsort(order)]
        w = v[permutation]
        alloc, stats = routes.moon(w.ravel(), 4096)
        if np.array_equal(role_codes(alloc), target):
            matches.append((i, w, [np.mean(w < 819.2), w.sum(1).max() / 32768, stats["moved_fraction"]]))
    if not matches:
        raise ValueError("No exact role match. Do not relax the frozen contract.")
    metrics = np.array([m for _, _, m in matches])
    center = np.median(metrics, axis=0)
    center[0] = np.mean(obs["cold_pct"]) / 100
    # Minimize absolute deviation in units of 2 percentage points / 0.2x / 2 pp.
    scores = (np.abs(metrics - center) / [0.02, 0.2, 0.02]).sum(1)
    i, w, _ = matches[int(scores.argmin())]
    # Randomize expert IDs within each home. Ties and final placement are checked again.
    counts = np.stack([rng.permutation(row) for row in w]).ravel()
    if not np.array_equal(role_codes(routes.moon(counts, 4096)[0]), target):
        raise ValueError("Role drift after ID permutation")
    return dict(**obs, matched=len(matches), draw=i, counts=counts.tolist())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cards", type=Path)
    ap.add_argument("api", type=Path)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    result = fit(observations(args.cards, args.api))
    with args.out.open("x", encoding="utf8", newline="\n") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    print(result["group"], result["matched"], result["draw"])
