"""Offline unit tests for EP32 stability-stress benchmark route generation."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

import stability_stress as ss

HERE = Path(__file__).resolve().parent


class TestStabilityStress(unittest.TestCase):
    def test_wave_plan_equivalence(self) -> None:
        """ForEachDhpRow and ForEachDhpRowWithNext must emit identical row visits across edge shapes."""
        cols = (ss.DEFAULT_FFN + ss.TILE_M - 1) // ss.TILE_M
        for rows in (1, 17, 83, 256, 257, 4179, 8275):
            for pivot_row in (0, 256, rows // 2, max(0, rows - 1)):
                for chunk in (1, 2, 3, 5):
                    plan = ss.WavePlan256(rows, ss.DEFAULT_FFN, ss.DEFAULT_CORES, pivot_row, 7, chunk)
                    if chunk > 1 and plan.chunks <= 1:
                        continue
                    for lane in (0, 1, 11, 20, 31):
                        a = plan.for_each_dhp_row(lane, cols, 5)
                        b = [(r, e, fc) for r, e, fc, _, _, _ in plan.for_each_dhp_row_with_next(lane, cols, 5)]
                        self.assertEqual(a, b)

    def test_tail_bidir_4k_and_8k_invariants(self) -> None:
        for tokens in (4096, 8192):
            route, meta = ss.build_tail_bidir(tokens, seed=20261225)
            rep = ss.report_frame(route, meta)
            self.assertEqual(route.shape, (32, tokens, 8))
            self.assertEqual(route.dtype, np.int32)
            # MoonEP triggered with bidirectional dual owner, cross-node replica, small replica, zero & tiny experts.
            self.assertGreaterEqual(rep["moon"]["dual_ranks"], 1)
            self.assertGreaterEqual(rep["moon"]["cross_replicas"], 1)
            self.assertGreaterEqual(rep["moon"]["small_replicas"], 1)
            self.assertGreaterEqual(rep["load"]["zero_experts"], 4)
            self.assertGreaterEqual(rep["tiny_experts_le32"], 3)
            # Both Owner (bvl-02 role) and Non-Owner (bvl-03 role) hit short-tail consecutive DB writes + empty holes.
            owner = rep["target_owner"]
            non_owner = rep["target_non_owner"]
            self.assertEqual(owner["role"], "owner_dual")
            self.assertEqual(non_owner["role"], "non_owner")
            self.assertGreaterEqual(len(owner["empty_home_slots"]), 2)
            self.assertGreaterEqual(len(non_owner["empty_home_slots"]), 2)
            self.assertGreaterEqual(owner["cross_expert_deferred_holes"], 1)
            self.assertGreaterEqual(non_owner["cross_expert_deferred_holes"], 1)
            owner_tail = next(s for s in owner["short_tail_slots"] if s["physical_slot"] == 7)
            non_owner_tail = next(s for s in non_owner["short_tail_slots"] if s["physical_slot"] == 7)
            self.assertEqual(owner_tail["tail_rows"], ss.DEFAULT_TAIL_ROWS)
            self.assertEqual(non_owner_tail["tail_rows"], ss.DEFAULT_TAIL_ROWS)
            self.assertEqual(owner_tail["any_full_to_tail_count"], 7)
            self.assertEqual(non_owner_tail["any_full_to_tail_count"], 7)

    def test_borrow_hotspot_preserves_histogram_and_concentrates_remote_sources(self) -> None:
        for tokens in (4096, 8192):
            base, base_meta = ss.build_tail_bidir(tokens, seed=20261225)
            hot, hot_meta = ss.build_borrow_hotspot(tokens, seed=20261225)
            np.testing.assert_array_equal(
                np.bincount(base.ravel(), minlength=256),
                np.bincount(hot.ravel(), minlength=256),
            )
            np.testing.assert_array_equal(ss.row_keys(base), ss.row_keys(hot))
            rep = ss.report_frame(hot, hot_meta)
            conc = rep["short_tail_source_concentration"]
            self.assertEqual(conc["remote_blade_fraction"], 1.0)
            self.assertGreater(conc["peak_over_median"], 2.0)
            self.assertEqual(rep["target_owner"]["role"], "owner_dual")
            self.assertEqual(rep["target_non_owner"]["role"], "non_owner")
            self.assertEqual(base_meta["owner_short_tail_expert"], hot_meta["owner_short_tail_expert"])
            owner_tail = next(s for s in rep["target_owner"]["short_tail_slots"] if s["physical_slot"] == 7)
            non_owner_tail = next(s for s in rep["target_non_owner"]["short_tail_slots"] if s["physical_slot"] == 7)
            self.assertEqual(owner_tail["any_full_to_tail_count"], 7)
            self.assertEqual(owner_tail["final_full_to_tail_count"], 7)
            self.assertEqual(non_owner_tail["any_full_to_tail_count"], 7)
            self.assertEqual(non_owner_tail["final_full_to_tail_count"], 7)

    def test_step_flip_transitions_and_determinism(self) -> None:
        frames_a, metas_a = ss.build_step_flip(4096, steps=8, seed=20261225)
        frames_b, metas_b = ss.build_step_flip(4096, steps=8, seed=20261225)
        np.testing.assert_array_equal(frames_a, frames_b)
        self.assertEqual(metas_a, metas_b)
        self.assertEqual(frames_a.shape, (8, 32, 4096, 8))
        rep = ss.report_step_flip(frames_a, metas_a)
        tr = rep["transitions"]
        self.assertGreaterEqual(tr["owner_non_owner_role_flips"], 14)
        self.assertGreaterEqual(tr["hot_to_empty_slot_flips"], 1)
        self.assertGreaterEqual(tr["empty_to_short_tail_slot_flips"], 1)
        self.assertEqual(len(rep["frames"]), 8)

    def test_validation_rejects_bad_arguments(self) -> None:
        with self.assertRaises(ValueError):
            ss.build_tail_bidir(500)
        with self.assertRaises(ValueError):
            ss.build_tail_bidir(4096, tail_rows=0)
        with self.assertRaises(ValueError):
            ss.build_tail_bidir(4096, tail_rows=97)
        with self.assertRaises(ValueError):
            ss.build_tail_bidir(4096, owner_rank=17, non_owner_rank=17)
        with self.assertRaises(ValueError):
            ss.build_step_flip(4096, steps=1)

    def test_cli_determinism_split_frames_and_errors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out1 = root / "flip1.npy"
            out2 = root / "flip2.npy"
            rep1 = root / "flip1.json"
            split = root / "frames"
            for out, rep, extra in [
                (out1, rep1, ["--split-frames", str(split)]),
                (out2, None, []),
            ]:
                cmd = [
                    sys.executable,
                    str(HERE / "stability_stress.py"),
                    "--mode",
                    "step-flip",
                    "--tokens",
                    "4096",
                    "--steps",
                    "4",
                    "--output",
                    str(out),
                    "--seed",
                    "20261225",
                    *extra,
                ]
                if rep is not None:
                    cmd += ["--report", str(rep)]
                proc = subprocess.run(cmd, cwd=root, capture_output=True, text=True, check=True)
                parsed = json.loads(proc.stdout)
                self.assertEqual(parsed["mode"], "step-flip")
                self.assertEqual(parsed["steps"], 4)
            np.testing.assert_array_equal(np.load(out1), np.load(out2))
            self.assertEqual(len(list(split.glob("step_*.npy"))), 4)
            saved = json.loads(rep1.read_text(encoding="utf-8"))
            self.assertEqual(saved["steps"], 4)

            bad = root / "bad.npy"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(HERE / "stability_stress.py"),
                    "--mode",
                    "tail-bidir",
                    "--tokens",
                    "4096",
                    "--tail-rows",
                    "200",
                    "--output",
                    str(bad),
                ],
                cwd=root,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertFalse(bad.exists())


if __name__ == "__main__":
    unittest.main()
