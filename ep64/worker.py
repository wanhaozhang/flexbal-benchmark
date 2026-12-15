"""Launch via torchrun on 8 x 8 NPUs. --check only probes source, CLI and input on CPU."""

import argparse
import hashlib
import json
import os
import socket
import subprocess
import sys
from pathlib import Path

from planner import require
from score import SPEC, STAGES, gate

from generate import CAP, HERE, LOCK, file_hash, verify

DRIVER = "experiments/megamoe/tests/w8a8/run_flexbal_training.py"


def flags(folder, output, mode):
    opts = [
        "--flexbal",
        "--flexbal-proportional",
        "--flexbal-planner",
        "device",
        "--compare-fixed-dw",
        "--fuse-shared-and-redispatch",
        "--no-save-dispatched-x",
        "--save-shared-gate-up",
        "--weight-grad-out",
        "--routes",
        str(folder / "routes.npy"),
        "--output",
        str(output),
        "--max-recv-tokens",
        str(CAP),
    ]
    if mode == "fixed":
        opts.append("--flexbal-fixed-owner")
    for k in (
        "seq",
        "hidden",
        "ffn",
        "expert_per_rank",
        "topk",
        "seed",
        "warmup",
        "loops",
        "weight_grad_dtype",
        "routed_master_dtype",
        "shared_precision",
        "weight_quant",
        "topk_weight_dtype",
        "topk_weight_values",
        "save_gmm1_output",
        "shared_activation",
        "swiglu_limit",
        "routed_scaling_factor",
        "data_profile",
        *STAGES,
    ):
        opts += ["--" + k.replace("_", "-"), str(SPEC[k])]
    return opts


def adapt(source):
    """Only edit the in-memory test harness. Fail on API drift, never patch kernels."""
    changes = [
        ("sys.path.insert(0, str(test_dir.parents[2]))", "sys.path.append(str(test_dir.parents[2]))"),
        (
            "                weight_quant=reference_weight_quant,\n",
            "                weight_quant=reference_weight_quant, weight_grad_dtype=grad_dtype,\n",
        ),
        (
            'weight_quant=reference_weight_quant)\n                check["fixed_owner_dw"]',
            'weight_quant=reference_weight_quant, weight_grad_dtype=grad_dtype)\n                check["fixed_owner_dw"]',
        ),
        (
            '            check["output_sha256"] =',
            """            check["outputs_finite"] = all(
                torch.isfinite(piece.cpu().float()).all().item()
                for value in values.values() if value.is_floating_point()
                for piece in value.detach().reshape(-1).split(1 << 20))
            check["output_sha256"] =""",
        ),
        (
            "        del inputs\n        if args.kernel_benchmark:",
            """        ep64_gate(report, dist, report_group, world)
        del inputs
        if args.kernel_benchmark:""",
        ),
    ]
    for old, new in changes:
        require(source.count(old) == 1, "review upstream driver change: " + old)
        source = source.replace(old, new)
    return source


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--repo", type=Path, required=True, help="DeepEP source checkout for the installed wheel"
    )
    p.add_argument("--input", type=Path, default=HERE / "out" / "p50")
    p.add_argument("--mode", choices=["fixed", "on"], default="on")
    p.add_argument("--output", type=Path)
    p.add_argument("--block", help="shared ID for a pair of jobs")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    repo, folder = args.repo.resolve(), args.input.resolve()
    output = (args.output or HERE / "out" / "dry-run").resolve()
    path = repo / DRIVER
    code = compile(adapt(path.read_text(encoding="utf8")), str(path), "exec")
    info = json.loads((folder / "manifest.json").read_bytes())
    require(
        info == json.loads(LOCK.read_bytes())[info["case"]]
        and file_hash(folder / "routes.npy") == info["route_sha256"],
        "not a frozen EP64 input",
    )
    command = flags(folder, output, args.mode)
    # Parse the actual upstream CLI before initializing the device.
    env = {"__file__": str(path), "__name__": "ep64_test_driver"}
    exec(code, env)  # noqa: S102 - explicitly supplied local DeepEP test driver
    sys.argv = [str(path), *command]
    config = vars(env["arguments"]())
    for k, v in dict(SPEC, flexbal_fixed_owner=args.mode == "fixed").items():
        require(config[k] == v, "unexpected driver option " + k)
    if args.check:
        verify(folder)
        print("CPU preflight passed:", info["case"], args.mode, info["route_sha256"])
        print(*command)
        return
    require(args.output and args.block, "pass --output and --block to launch")
    require(
        os.environ.get("WORLD_SIZE") == "64" and os.environ.get("LOCAL_WORLD_SIZE") == "8",
        "requires 8 nodes of 8 ranks",
    )
    rank = int(os.environ["RANK"])
    require(not (output / "report.json").exists(), "use a new shared output directory")
    work = output / f"work_{rank}"
    work.mkdir(parents=True, exist_ok=False)
    os.chdir(work)
    os.environ["DEEPEP_MEGAMOE_FLEXBAL_PLANNER"] = "device"
    os.environ.setdefault(
        "DEEPEP_SHMEM_ENDPOINT",
        "tcp://" + os.environ["MASTER_ADDR"] + ":" + str(int(os.environ["MASTER_PORT"]) + 1),
    )
    import torch_npu  # noqa: F401 - register Ascend before loading the native extension
    from deep_ep_experimental.megamoe import _C

    require(not _C.timer_enabled, "use a Timer-OFF wheel")
    protocol = hashlib.sha256()
    for name in ["worker.py", "score.py", "planner.py", "generate.py", "frozen.json"]:
        protocol.update((HERE / name).read_bytes())
    meta = {
        "block": args.block,
        "case": info["case"],
        "mode": args.mode,
        "route": info["route_sha256"],
        "protocol": protocol.hexdigest(),
        "driver": file_hash(path),
        "binary": file_hash(Path(_C.__file__)),
        "commit": subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip(),
    }

    def before_warmup(report, dist, group, world):
        reports = [None] * world
        report.update(ep64=meta, host=os.environ.get("EP64_NODE_ID") or socket.gethostname())
        dist.all_gather_object(reports, report, group=group)
        hosts = [r["host"] for r in reports]
        require(
            len(set(hosts)) == 8 and hosts == [h for h in hosts[::8] for _ in range(8)],
            "require 8 distinct contiguous hosts; set EP64_NODE_ID if container hostnames repeat",
        )
        for r in reports:
            r["ep64"]["hosts"] = hosts[::8]
        meta["hosts"] = hosts[::8]
        worst = gate(reports)
        if rank == 0:
            (output / "checks.json").write_text(json.dumps(reports), encoding="utf8")
            print("EP64 checks passed before warmup, max dW rel L2", worst, flush=True)

    env["ep64_gate"] = before_warmup
    env["main"]()


if __name__ == "__main__":
    main()
