"""Build one EP32 VLM15-S18 replay without touching P50-corr."""
import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import p50_corr
import routes

NAME = "vlm15_s18"
SEED = 20261216
CAPACITY = 37888


def role_codes(alloc):
    guests = alloc.copy()
    guests[np.arange(256), np.arange(256) // 8] = 0
    return 2 * (guests > 0).sum(0) + (guests.reshape(32, -1).sum(1) > 0)


def metrics(v, src, allocation):
    guest = allocation.copy()
    guest[np.arange(256), np.arange(256) // 8] = 0
    codes = role_codes(allocation)
    peer = routes.traffic(src, allocation)
    return dict(**routes.load_stats(v, 4096), **routes.moon(v, 4096)[1], **routes.matrix_stats(peer),
                owners=int((codes % 2).sum()), helpers=int((codes >= 2).sum()),
                cold_pct=float(100 * np.mean(v < 4096 * 0.2)),
                incoming=(codes // 2).tolist(), needs_sum=(codes % 2).tolist(),
                home_loads=v.reshape(32, 8).sum(1).tolist(), received=allocation.sum(0).tolist(),
                owner_contributions=(guest > 0).reshape(32, -1).sum(1).tolist())


def synth(counts):
    rng = np.random.default_rng(SEED)
    base = np.stack([routes.reconstruct(c, rng) for c in routes.distribute(counts, 4096)])
    rng = np.random.default_rng(SEED)
    assigned = p50_corr.assign(base, rng)
    ids = p50_corr.sequence(assigned, rng)
    np.testing.assert_array_equal(routes.count_routes(assigned, 4096), routes.count_routes(ids, 4096))
    return ids, p50_corr.profile(base, ids)


def build(out):
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    spec = json.loads((HERE / "profile.json").read_bytes())
    v = np.asarray(spec["counts"], dtype=np.int64)
    if v.shape != (256,) or v.min() < 0 or v.max() > 131072 or v.sum() != 1048576:
        raise ValueError("Invalid expert histogram")
    alloc, _ = routes.moon(v, 4096)
    np.testing.assert_array_equal(role_codes(alloc), spec["all_roles"][spec["group"]])
    if alloc.sum(0).max() > CAPACITY:
        raise ValueError("FP32 replay capacity exceeded")
    ids, correlation = synth(v)
    src = routes.count_routes(ids, 4096)
    np.testing.assert_array_equal(src.sum(0), v)
    off = src.reshape(32, 32, 8).sum(2)
    on = routes.traffic(src, alloc)
    report = metrics(v, src, alloc)
    report.update(correlation=correlation, profile_sha256=routes.sha(HERE / "profile.json"))
    route, meta = f"routes/{NAME}.npy", f"meta/{NAME}.npz"
    (out / "routes").mkdir(parents=True)
    (out / "meta").mkdir()
    np.save(out / route, ids, allow_pickle=False)
    # Store uncompressed so zlib versions cannot change the metadata digest.
    np.savez(out / meta, global_counts=v, source_counts=src, allocation_cpu=alloc,
             peer_rows_off=off, peer_rows_on_cpu=on)
    inputs = dict(route=route, meta=meta, route_sha256=routes.sha(out / route),
                  meta_sha256=routes.sha(out / meta), frames=1)
    report["inputs"] = inputs
    (out / "summary.json").write_bytes((json.dumps(report, indent=2) + "\n").encode())
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=HERE / "out")
    dest = ap.parse_args().out.resolve()
    if dest.exists():
        raise FileExistsError(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp) / "case"
        report = build(stage)
        frozen = json.loads((HERE / "frozen.json").read_bytes())
        for key in ("inputs", "profile_sha256", "rank_peak_rows"):
            if report[key] != frozen[key]:
                raise ValueError(f"Drift in {key}. Check NumPy and the profile.")
        stage.rename(dest)
    print(dest, report["inputs"])


if __name__ == "__main__":
    main()
