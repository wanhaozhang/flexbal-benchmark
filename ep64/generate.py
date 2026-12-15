"""Build just one EP64 200B replay, or verify a previously generated one."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from planner import (
    CROSS,
    HOME,
    NODE,
    E,
    H,
    K,
    M,
    R,
    features,
    placement,
    plan,
    remap,
    require,
)
from synthesis import assign, make, row_keys, sequence

HERE = Path(__file__).resolve().parent
RECIPES = json.loads((HERE / "recipes.json").read_bytes())
CAP = RECIPES["capacity"]
CASES = RECIPES["cases"]
LOCK = HERE / "frozen.json"


def dumps(obj):
    return json.dumps(obj, indent=2, allow_nan=False, default=lambda x: x.item()) + "\n"


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def logical_hash(ids):
    data = io.BytesIO()
    np.save(data, ids, allow_pickle=False)
    return hashlib.sha256(data.getvalue()).hexdigest()


def synthesize(case):
    spec = CASES[case]
    base = make(np.asarray(spec["counts"], np.int64), spec["seed"])
    rng = np.random.default_rng(spec["seed"] + 1)
    shifted = assign(base, rng)
    ids = sequence(shifted, rng)
    np.testing.assert_array_equal(row_keys(base), row_keys(ids))
    np.testing.assert_array_equal(np.sort(shifted.reshape(R, -1)), np.sort(ids.reshape(R, -1)))
    return ids


def describe(case, ids):
    spec = CASES[case]
    require(ids.shape == (R, M, K) and ids.dtype == np.int32, "expected int32 [64,4096,8]")
    require(
        ids.min() >= 0 and ids.max() < E and np.all(np.diff(np.sort(ids, axis=2)) > 0),
        "invalid or repeated Top8 expert",
    )
    src = np.stack([np.bincount(x.ravel(), minlength=E) for x in ids]).astype(np.int64)
    v = src.sum(0)
    np.testing.assert_array_equal(v, spec["counts"])
    fixed = np.zeros((E, R), np.int64)
    fixed[np.arange(E), HOME] = v
    a = placement(v)
    require(features(v, a) == spec["stats"], "placement drift")
    slots, rows, q, digest = plan(src, a, CAP)
    _, _, _, fixed_digest = plan(src, fixed, CAP)
    off, on = src.reshape(R, R, H).sum(2), q.sum(1)
    physical = remap(ids, slots, q)
    np.testing.assert_array_equal(
        np.bincount(physical.ravel(), minlength=R * 2 * H).reshape(R, 2 * H), rows
    )
    dest = physical // (2 * H)
    for s in range(R):
        pairs = ids[s].ravel() * R + dest[s].ravel()
        np.testing.assert_array_equal(np.bincount(pairs, minlength=E * R).reshape(E, R), q[s])
    overlap = (ids[:, 1:, :, None] == ids[:, :-1, None, :]).sum((2, 3))

    def traffic(matrix, targets):
        remote = matrix[CROSS]
        nodes = matrix.reshape(R // NODE, NODE, R // NODE, NODE).sum((1, 3))
        np.fill_diagonal(nodes, 0)
        fan = 1 + np.count_nonzero(np.diff(np.sort(targets, axis=2)), axis=2)
        return {
            "rank_min": matrix.sum(0).min(),
            "rank_max": matrix.sum(0).max(),
            "cross_rows": remote.sum(),
            "busiest_node_pair": nodes.max(),
            "busiest_cross_rank_pair": remote.max(),
            "cross_rank_cv": round(float(remote.std() / remote.mean()), 6),
            "distinct_targets_per_token": round(float(fan.mean()), 6),
        }

    info = {
        "case": case,
        "key": spec["key"],
        "population_percentile": spec["percentile"],
        "ep": R,
        "tokens_per_rank": M,
        "experts": E,
        "topk": K,
        "hidden": 3584,
        "ffn": 1792,
        "home_experts": H,
        "shared_experts": 1,
        "capacity": CAP,
        "seed": spec["seed"],
        "route_sha256": logical_hash(ids),
        "plan_digest": {"on": digest, "fixed": fixed_digest},
        "changed_tokens": np.any(ids // H != dest, axis=2).sum(),
        "moved_rows": (ids // H != dest).sum(),
        "stats": spec["stats"],
        "adjacent_overlap": round(float(overlap.mean()), 6),
        "adjacent_ge3": round(float((overlap >= 3).mean()), 6),
        "fixed": traffic(off, ids // H),
        "on": traffic(on, dest),
    }
    arrays = {
        "global_counts": v,
        "source_counts": src,
        "allocation_cpu": a,
        "peer_rows_off": off,
        "peer_rows_on_cpu": on,
        "source_quota": q,
        "slot_expert": slots,
        "slot_rows": rows,
    }
    return json.loads(dumps(info)), arrays, physical


def validate(case, info):
    frozen = json.loads(LOCK.read_bytes())[case]
    require(info == frozen, "input or planner drift; use numpy==2.5.5 and the shipped recipes")


def verify(folder):
    saved = json.loads((folder / "manifest.json").read_bytes())
    case = saved["case"]
    path = folder / "routes.npy"
    info, arrays, phys = describe(case, np.load(path, allow_pickle=False))
    validate(case, info)
    require(saved == info and file_hash(path) == info["route_sha256"], "manifest or NPY mismatch")
    with np.load(folder / "meta.npz", allow_pickle=False) as meta:
        require(set(meta.files) == set(arrays), "unexpected metadata")
        for k, arr in arrays.items():
            np.testing.assert_array_equal(meta[k], arr, strict=True)
    if (folder / "physical_ids.npy").exists():
        np.testing.assert_array_equal(np.load(folder / "physical_ids.npy"), phys, strict=True)
    return info


def build(case, folder, export=False):
    require(not folder.exists(), "use a new output directory")
    ids = synthesize(case)
    info, arrays, phys = describe(case, ids)
    validate(case, info)
    folder.mkdir(parents=True)
    np.save(folder / "routes.npy", ids)
    np.savez_compressed(folder / "meta.npz", **arrays)
    if export:
        np.save(folder / "physical_ids.npy", phys)
        with (folder / "slots.csv").open("w", newline="", encoding="utf8") as f:
            w = csv.writer(f)
            w.writerow(["rank", "slot", "logical_expert", "rows"])
            for r, j in np.ndindex(R, 2 * H):
                w.writerow([r, j, arrays["slot_expert"][r, j], arrays["slot_rows"][r, j]])
    (folder / "manifest.json").write_text(dumps(info), encoding="utf8")
    return verify(folder)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case", choices=CASES, default="p50")
    p.add_argument("--out", type=Path)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--export", action="store_true", help="also save physical_ids.npy and slots.csv")
    args = p.parse_args()
    folder = args.out or HERE / "out" / args.case
    info = verify(folder) if args.verify else build(args.case, folder, args.export)
    require(info["case"] == args.case, "wrong case for folder")
    print(folder.resolve())
    print(dumps(info))
