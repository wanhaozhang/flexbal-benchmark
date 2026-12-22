"""CPU-only compatibility and negative checks using the staged DeepEP protocol."""
import json
import sys
from pathlib import Path

import numpy as np

from build_case import HERE, role_codes, routes


def check(controller_dir):
    sys.path.insert(0, str(controller_dir.resolve()))
    import controller
    import placement
    import protocol
    import quality
    import worker

    local = controller_dir / "vlm15.local.json"
    manifest = json.loads((HERE / "frozen.json").read_bytes())
    recipe = json.loads((HERE / "profile.json").read_bytes())
    if local.exists():
        cfg = controller.load_config(local)
        for key, value in manifest["inputs"].items():
            assert cfg["inputs"][key] == value
    for name in protocol.PROTOCOL_FILES:
        assert (controller_dir / name).is_file(), name
    lock = dict(manifest["inputs"], files={}, model="200b", train_policy="fp32_bf16_replay",
                numeric_profile="fp32", capacity=37888, pipeline="auto", planner="device",
                owner_all_peer_get=True, automatic_transport=True, timer_detail=False, kernel_gap_ms=2)
    worker.WORK = HERE / "out"
    ids = worker.inputs(lock)
    try:
        protocol.workload(dict(lock, meta_sha256="0" * 64))
    except (ValueError, RuntimeError):
        pass
    else:
        raise AssertionError("Mismatched metadata accepted")
    for kind in ("perf", "timer"):
        cfg = protocol.phase_config(lock, kind)
        assert cfg["routes"].endswith("/vlm15_s18.npy")
        assert cfg["weight_grad_dtype"] == cfg["topk_weight_dtype"] == "fp32"
        assert cfg["weight_provider"] == "slot0" and cfg["max_recv_tokens"] == 37888
        assert cfg["timer"] == (kind == "timer") and cfg["swiglu_limit"] == 10
        assert cfg["routed_scaling_factor"] == 2.5
    oracle = placement.expected_placement(ids, 3584, 1792, 37888)
    np.testing.assert_array_equal(role_codes(oracle.allocation), recipe["all_roles"][recipe["group"]])
    meta = worker.WORK / lock["meta"]
    with np.load(meta) as m:
        np.testing.assert_array_equal(m["global_counts"], recipe["counts"])
        np.testing.assert_array_equal(oracle.allocation, m["allocation_cpu"])
        np.testing.assert_array_equal(m["peer_rows_on_cpu"], routes.traffic(m["source_counts"], oracle.allocation))
        np.testing.assert_array_equal(m["peer_rows_off"], m["source_counts"].reshape(32, 32, 8).sum(2))
    # Exercise the device report schema with synthetic reports only.
    reports = [dict(rank=i, replica_copies=oracle.copies, physical_slot_counts=oracle.execution_counts[i],
                    flexbal_receive_counts=oracle.allocation.sum(0), plan_digest="a" * 64) for i in range(32)]
    gate = quality.validate_placement(reports, meta, "device", config=cfg, routes=ids)
    assert gate["replicas"] == manifest["replicas"] and gate["max_received"] == manifest["plan_peak"]
    print("CPU OK: 32 roles, 256x32 allocation, quotas, perf/timer config, invalid hash rejection")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Do not use -O")
    check(Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "staged")
