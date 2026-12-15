"""Offline tests. No torch, NPU, network or private logs required."""

import json
import os
import runpy
import unittest
from copy import deepcopy
from pathlib import Path

import numpy as np
from planner import AVG, HOME, E, H, R, placement, quota
from score import EXPECTED, SPEC, paired, summarize
from select_cases import project

from generate import CAP, CASES, LOCK, describe, synthesize


def mock_report():
    f = json.loads(LOCK.read_bytes())["p50"]
    run = {
        "block": "pair1",
        "case": "p50",
        "route": f["route_sha256"],
        "mode": "on",
        "hosts": list(range(8)),
        "driver": "driver",
        "protocol": "protocol",
        "binary": "test",
        "commit": "test",
    }
    ranks = []
    for i in range(R):
        dws = [{"expert": i * H + j, "relative_l2": 0.0, "max_abs": 0.0, "nonfinite": 0} for j in range(H)]
        # Slowest rank alternates; max of rank medians gives the wrong answer.
        times = [10 if j % 2 == i else 8 for j in range(30)]
        samples = {"forward": [2] * 30, "backward": [v - 2 for v in times], "complete": times}
        ranks.append(
            {
                "rank": i,
                "ep64": run,
                "plan_digest": f["plan_digest"]["on"],
                "outputs_finite": True,
                "udma_stages": 31,
                "bitwise_equal": dict.fromkeys(EXPECTED, True),
                "weight_grad_dtypes": dict.fromkeys(["dw1", "dw2"], "torch.bfloat16"),
                "physical_slot_counts": [4096] * 8,
                "flexbal_receive_counts": [AVG] * R,
                "fixed_owner_dw": {"dw1": dws, "dw2": dws},
                "symmetric_window_bytes": 1024,
                "event_ms": samples,
                "kernel_ms": deepcopy(samples),
            }
        )
    return {"ep": R, "passed": True, "config": dict(SPEC, flexbal_fixed_owner=False), "ranks": ranks}


class Protocol(unittest.TestCase):
    def test_projection(self):
        raw = np.full((2, 384), 4096, dtype=np.int64)
        raw[1, :2] += [400, -400]
        v = project(raw)
        self.assertTrue((v[0] == 8192).all())
        self.assertTrue((v.reshape(2, R, H).sum(2) == AVG).all())
        self.assertTrue((v[1, 4:] == 8192).all())

    def test_no_ep32_fragment_exception(self):
        v = np.full(E, 8192)
        v[0] += 6001
        v[H] -= 6000
        v[8 * H] -= 1
        a = placement(v)
        self.assertEqual(a[:H, 8].sum(), 1)
        np.testing.assert_array_equal(a.sum(1), v)

    def test_quota_ties(self):
        src = np.zeros((R, E), dtype=int)
        src[:3, 7] = 1
        dest = np.zeros((E, R), dtype=int)
        dest[7, [1, 2]] = [1, 2]
        self.assertEqual(quota(src, dest)[0, 7, 1], 1)

    def test_both_frozen_cases(self):
        # Full route validation in memory; nothing is written.
        for case in CASES:
            with self.subTest(case=case):
                ids = synthesize(case)
                info, meta, phys = describe(case, ids)
                self.assertEqual(json.loads(LOCK.read_bytes())[case], info)
                self.assertTrue((meta["slot_rows"].sum(1) == AVG).all())
                self.assertLessEqual(info["fixed"]["rank_max"], CAP)
                self.assertEqual(int((phys // 8 != HOME[ids]).sum()), info["moved_rows"])
                if os.getenv("DEEPEP_SRC"):
                    path = (
                        Path(os.environ["DEEPEP_SRC"])
                        / "experiments/megamoe/python/deep_ep_experimental/megamoe/balancing_plan.py"
                    )
                    ref = runpy.run_path(str(path))
                    src = meta["source_counts"]
                    q = ref["_proportional_source_quota"](src, meta["allocation_cpu"])
                    np.testing.assert_array_equal(q, meta["source_quota"])
                    plan = ref["plan_from_quota"](
                        src, meta["slot_expert"][:, H:], q, home_experts=H, max_recv_tokens=CAP
                    )
                    self.assertEqual(plan.digest, info["plan_digest"]["on"])
                    for r in range(R):
                        np.testing.assert_array_equal(
                            phys[r], ref["remap_physical_ids_fast"](plan, r, ids[r])
                        )
                    fixed = ref["identity_plan"](src, home_experts=H, replica_slots=H, max_recv_tokens=CAP)
                    self.assertEqual(fixed.digest, info["plan_digest"]["fixed"])
                ids[0, 0, 0] = ids[0, 0, 1]
                with self.assertRaises(ValueError):
                    describe(case, ids)

    def test_round_max_and_pairing(self):
        result = summarize(mock_report())
        self.assertEqual(result["event_ms"]["complete"]["p50_ms"], 10)
        other = deepcopy(result)
        other["run"]["block"] = "another"
        with self.assertRaises(ValueError):
            paired(result, other)
        other["run"].update(block="pair1", mode="fixed", binary="different")
        with self.assertRaises(ValueError):
            paired(other, result)

    def test_invalid_reports(self):
        for mutate in (
            lambda rs: rs.pop(),
            lambda rs: rs[10].update(plan_digest="wrong"),
            lambda rs: rs[3]["fixed_owner_dw"]["dw1"][0].update(relative_l2=100.0),
            lambda rs: rs[1]["kernel_ms"]["complete"].pop(),
            lambda rs: rs[2]["bitwise_equal"].update(shared_dw1=False),
        ):
            report = mock_report()
            mutate(report["ranks"])
            with self.assertRaises(ValueError):
                summarize(report)


if __name__ == "__main__":
    unittest.main()
