"""Gate EP64 reports, then summarize synchronized rounds and optional paired runs."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from planner import H, R, require

from generate import CAP, LOCK, dumps

EXPECTED = {"y", "counts", "dx", "dtopk_weights", "dw1", "dw2", "shared_dw1", "shared_dw2"}
STAGES = (
    "forward_dispatch",
    "forward_combine",
    "backward_redispatch",
    "backward_dispatch",
    "backward_combine",
)
IDEAL = 6 * 4096 * 3584 * 1792 * 9 / (864 * 1e9)  # ms per card forward, one shared expert
SPEC = dict(
    seq=4096,
    hidden=3584,
    ffn=1792,
    expert_per_rank=4,
    topk=8,
    seed=20260825,
    warmup=5,
    loops=30,
    weight_grad_dtype="bf16",
    routed_master_dtype="bf16",
    weight_grad_out=True,
    shared_expert="fused",
    shared_precision="mxfp8",
    shared_backward="fused",
    save_shared_gate_up=True,
    weight_quant="2d",
    save_gmm1_output="mxfp8",
    save_dispatched_x=False,
    dispatch_bf16=False,
    topk_weight_dtype="bf16",
    topk_weight_values="bf16-rounded",
    shared_activation="swiglu",
    swiglu_limit=0,
    routed_scaling_factor=1,
    flexbal=True,
    flexbal_proportional=True,
    flexbal_planner="device",
    flexbal_owner_push=False,
    flexbal_locality_quota=False,
    compare_fixed_dw=True,
    fuse_shared_and_redispatch=True,
    max_recv_tokens=CAP,
    timer=False,
    kernel_benchmark=None,
    microbatches=0,
    skip=None,
    data_profile="random",
    **dict.fromkeys(STAGES, "udma"),
)


def gate(ranks):
    require(len(ranks) == R and [r["rank"] for r in ranks] == list(range(R)), "expected ranks 0..63")
    run = ranks[0]["ep64"]
    require(all(r["ep64"] == run for r in ranks), "different builds, inputs or jobs across ranks")
    mode = run["mode"]
    frozen = json.loads(LOCK.read_bytes())[run["case"]]
    require(run["route"] == frozen["route_sha256"] and mode in ("on", "fixed"), "wrong route or mode")
    worst = 0.0
    for i, r in enumerate(ranks):
        require(r["plan_digest"] == frozen["plan_digest"][mode], f"placement mismatch R{i}")
        require(r["udma_stages"] == 31 and r["outputs_finite"] is True, f"UDMA or finite check R{i}")
        require(
            set(r["bitwise_equal"]) == EXPECTED and all(x is True for x in r["bitwise_equal"].values()),
            f"bitwise mismatch R{i}",
        )
        require(all(r["weight_grad_dtypes"][k] == "torch.bfloat16" for k in ("dw1", "dw2")), "dW dtype")
        require(
            len(r["physical_slot_counts"]) == 2 * H
            and sum(r["physical_slot_counts"]) == r["flexbal_receive_counts"][i],
            "slot counts",
        )
        for key in ("dw1", "dw2"):
            checks = r["fixed_owner_dw"][key]
            require(
                [x["expert"] for x in checks] == list(range(i * H, (i + 1) * H)), "missing home gradients"
            )
            for x in checks:
                require(
                    x["nonfinite"] == 0 and math.isfinite(x["max_abs"]) and 0 <= x["relative_l2"] <= 0.02,
                    f"unsplit dW mismatch R{i}",
                )
                worst = max(worst, x["relative_l2"])
    return worst


def summarize(report):
    require(report["passed"] is True and report["ep"] == R, "failed or wrong EP")
    ranks = report["ranks"]
    worst = gate(ranks)
    run = ranks[0]["ep64"]
    expected = dict(SPEC, flexbal_fixed_owner=run["mode"] == "fixed")
    for k, v in expected.items():
        require(report["config"][k] == v, "unexpected " + k)
    out = {
        "run": run,
        "max_unsplit_dw_rel_l2": worst,
        "checks": R * len(EXPECTED),
        "window_mib": max(r["symmetric_window_bytes"] for r in ranks) / 2**20,
    }
    for kind in ("event_ms", "kernel_ms"):
        out[kind] = {}
        for scope, scale in [("forward", 1), ("backward", 2), ("complete", 3)]:
            x = np.asarray([r[kind][scope] for r in ranks], dtype=float)
            require(x.shape == (R, 30) and np.isfinite(x).all() and x.min() > 0, "invalid samples")
            mx = x.max(0)
            p50, p95 = np.percentile(mx, [50, 95])
            out[kind][scope] = {
                "p50_ms": p50,
                "p95_ms": p95,
                "mfu_pct": 100 * scale * IDEAL / p50,
                "rank_max_ms": mx.tolist(),
                "slowest_rank": x.argmax(0).tolist(),
            }
    return out


def paired(base, candidate):
    a, b = base["run"], candidate["run"]
    for field in ("case", "route", "block", "hosts", "driver", "protocol"):
        require(a[field] == b[field], "unpaired " + field)
    require(b["mode"] == "on", "candidate must be ON")
    if a["mode"] == "fixed":
        require(a["binary"] == b["binary"] and a["commit"] == b["commit"], "different Fixed/ON build")
    return {
        k: base[k]["complete"]["p50_ms"] / candidate[k]["complete"]["p50_ms"]
        for k in ("event_ms", "kernel_ms")
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--baseline", type=Path)
    args = parser.parse_args()
    result = summarize(json.loads(args.report.read_bytes()))
    if args.baseline:
        require(not args.baseline.samefile(args.report), "duplicate report")
        result["speedup_x"] = paired(summarize(json.loads(args.baseline.read_bytes())), result)
    print(dumps(result), end="")
