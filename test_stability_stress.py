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

    def test_sparse_combine_burst_4k_and_8k_invariants(self) -> None:
        for tokens in (4096, 8192):
            route, meta = ss.build_sparse_combine_burst(tokens, seed=20261225)
            rep = ss.report_frame(route, meta)
            self.assertEqual(route.shape, (32, tokens, 8))
            self.assertEqual(route.dtype, np.int32)
            # MoonEP remains active with dual owner + replicas.
            self.assertGreaterEqual(rep["moon"]["dual_ranks"], 1)
            self.assertGreaterEqual(rep["moon"]["cross_replicas"], 1)
            audit = rep["sparse_combine_audit"]
            # Two full M-row experts funneled from a single remote source rank -> >= 5 mid-wave flushes at 4K, >= 10 at 8K.
            self.assertEqual(audit["max_single_peer_slot_rows"], tokens)
            self.assertGreaterEqual(audit["estimated_midwave_flushes_on_peak_slot"], 5 if tokens == 4096 else 10)
            # Single 256-row tile with all 32 distinct source peers + 1-row-per-peer binary-search boundary.
            self.assertEqual(audit["max_distinct_peers_in_one_tile"], 32)
            self.assertGreaterEqual(audit["one_row_per_peer_slots"], 1)
            # Verify the burst source rank actually contributes 100% of both burst experts.
            src = meta["burst_src_rank"]
            for e in meta["burst_experts"]:
                self.assertEqual(int((route[src] == e).sum()), tokens)

    def test_all_home_empty_guest_4k_and_8k_invariants(self) -> None:
        for tokens in (4096, 8192):
            route, meta = ss.build_all_home_empty_guest(tokens, seed=20261225)
            rep = ss.report_frame(route, meta)
            self.assertEqual(route.shape, (32, tokens, 8))
            self.assertEqual(route.dtype, np.int32)
            ext = rep["extreme_topology_audit"]
            # Rank 20 has all 8 home experts empty (0 rows) and receives >= 4 cross-node guest replicas.
            self.assertIn(meta["empty_home_rank"], ext["all_home_empty_ranks"])
            self.assertEqual(rep["moon"]["min_home_rows"], 0)
            self.assertGreaterEqual(ext["max_guest_slots_on_empty_home_rank"], 4)
            # At least 3 experts have home_rows == 0 while remote guest > 0 (SumTile-from-zero race boundary).
            self.assertGreaterEqual(len(ext["replicated_empty_home_experts"]), 3)
            # One super-hot expert split across 4 cross-node guest replicas + owner fanout >= 4.
            self.assertGreaterEqual(ext["max_split_per_expert"], 4)
            self.assertGreaterEqual(rep["moon"]["max_owner_copies"], 4)
            if tokens == 4096:
                self.assertLessEqual(rep["load"]["native_capacity"], 78080)

    def test_quant_edges_4k_and_8k_invariants(self) -> None:
        for tokens in (4096, 8192):
            route, meta = ss.build_quant_edges(tokens, seed=20261225)
            rep = ss.report_frame(route, meta)
            self.assertEqual(route.shape, (32, tokens, 8))
            self.assertEqual(route.dtype, np.int32)
            qa = rep["quant_edge_audit"]
            # Every single one of the 22 MXFP8 col-quant / tile-pad edge row counts must appear.
            self.assertEqual(qa["covered_count"], len(ss.QUANT_EDGE_SIZES))
            self.assertEqual(qa["covered_edge_sizes"], list(ss.QUANT_EDGE_SIZES))
            # Odd non-32-aligned guest replica must also be present under MoonEP.
            self.assertGreaterEqual(qa["non_32_aligned_guest_slots"], 1)
            self.assertGreaterEqual(rep["moon"]["replicas"], 1)

    def test_bypass_flap_transitions_and_determinism(self) -> None:
        for tokens in (4096, 8192):
            frames_a, metas_a = ss.build_bypass_flap(tokens, steps=8, seed=20261225)
            frames_b, metas_b = ss.build_bypass_flap(tokens, steps=8, seed=20261225)
            np.testing.assert_array_equal(frames_a, frames_b)
            self.assertEqual(metas_a, metas_b)
            self.assertEqual(frames_a.shape, (8, 32, tokens, 8))
            rep = ss.report_bypass_flap(frames_a, metas_a)
            tr = rep["transitions"]
            self.assertEqual(tr["identity_bypass_steps"], 2)
            self.assertEqual(tr["active_replica_steps"], 6)
            self.assertGreaterEqual(tr["bypass_to_active_flips"], 2)
            self.assertGreaterEqual(tr["active_to_bypass_flips"], 1)
            # Step 0 is exact 1.15x bypass (0 replicas), Step 1 is threshold+1 (>= 1 replica).
            self.assertEqual(rep["frames"][0]["moon"]["replicas"], 0)
            self.assertGreaterEqual(rep["frames"][1]["moon"]["replicas"], 1)
            # Step 2 hits all-empty-home + replicated-empty-home, Step 3 hits sparse burst, Step 5 hits all 22 quant edges.
            self.assertEqual(rep["frames"][2]["moon"]["min_home_rows"], 0)
            self.assertGreaterEqual(len(rep["frames"][2]["extreme_topology_audit"]["replicated_empty_home_experts"]), 3)
            self.assertEqual(rep["frames"][3]["sparse_combine_audit"]["max_single_peer_slot_rows"], tokens)
            self.assertEqual(rep["frames"][5]["quant_edge_audit"]["covered_count"], len(ss.QUANT_EDGE_SIZES))

    def test_slot8_cyclic_4k_and_8k_invariants(self) -> None:
        for tokens in (4096, 8192):
            route, meta = ss.build_slot8_cyclic(tokens, seed=20261225)
            rep = ss.report_frame(route, meta)
            self.assertEqual(route.shape, (32, tokens, 8))
            self.assertEqual(route.dtype, np.int32)
            ext = rep["extreme_topology_audit"]
            # Exact 8/8 guest replica slot saturation on rank 4 (filling physical slots 8..15).
            self.assertEqual(rep["moon"]["max_helper_copies"], 8)
            self.assertEqual(ext["max_guest_slots"], 8)
            self.assertIn(4, ext["full_8_guest_slot_ranks"])
            # True 4-node cross-node directed cycle (0->1->2->3->0) + high dual-role fanout.
            self.assertTrue(ext["has_4node_cross_cycle"])
            self.assertGreaterEqual(rep["moon"]["dual_ranks"], 4)
            self.assertGreaterEqual(rep["moon"]["cross_replicas"], 20)
            self.assertGreaterEqual(len(ext["all_home_empty_ranks"]), 3)
            self.assertGreaterEqual(len(ext["replicated_empty_home_experts"]), 7)
            if tokens == 4096:
                self.assertLessEqual(rep["load"]["native_capacity"], 78080)
            else:
                self.assertLessEqual(rep["moon"]["plan_peak"], 75520)

    def test_longrun_cycle_and_jitter_schedule(self) -> None:
        frames_a, metas_a = ss.build_longrun_cycle(4096, steps=10, seed=20261225)
        frames_b, metas_b = ss.build_longrun_cycle(4096, steps=10, seed=20261225)
        np.testing.assert_array_equal(frames_a, frames_b)
        self.assertEqual(metas_a, metas_b)
        self.assertEqual(frames_a.shape, (10, 32, 4096, 8))
        rep = ss.report_longrun_cycle(frames_a, metas_a, seed=20261225)
        self.assertEqual(rep["summary"]["max_guest_slots_seen"], 8)
        self.assertTrue(rep["summary"]["has_4node_cross_cycle_step"])
        self.assertGreaterEqual(rep["summary"]["identity_bypass_steps"], 1)
        self.assertGreaterEqual(rep["summary"]["active_replica_steps"], 9)
        sched = rep["straggler_jitter_schedule_1000"]
        self.assertEqual(len(sched), 40)
        for entry in sched:
            self.assertEqual(len(entry["slow_ranks"]), 2)
            # Slow ranks must come from distinct nodes.
            self.assertNotEqual(entry["slow_ranks"][0] // 8, entry["slow_ranks"][1] // 8)

    def test_varbs_cycle_4k_and_8k_invariants(self) -> None:
        for tokens in (4096, 8192):
            frames, metas = ss.build_varbs_cycle(tokens, seed=20261225)
            rep = ss.report_varbs_cycle(frames, metas)
            self.assertEqual(len(frames), 9)
            self.assertGreaterEqual(rep["summary"]["full_batch_steps"], 3)
            self.assertGreaterEqual(rep["summary"]["partial_batch_steps"], 5)
            self.assertGreaterEqual(rep["summary"]["non_64_aligned_steps"], 2)
            self.assertGreaterEqual(rep["summary"]["active_replica_steps"], 5)
            self.assertGreaterEqual(rep["summary"]["identity_bypass_steps"], 2)
            for f, m in zip(frames, metas):
                self.assertEqual(f.shape, (32, m["tokens_per_rank"], 8))
                self.assertEqual(f.dtype, np.int32)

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
        with self.assertRaises(ValueError):
            ss.build_bypass_flap(4096, steps=1)
        with self.assertRaises(ValueError):
            ss.build_all_home_empty_guest(4096, empty_home_rank=3, feeder_owner_rank=4)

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

            # Verify new single-frame and multi-step CLI modes.
            for mode in ("sparse-combine-burst", "all-home-empty-guest", "quant-edges", "slot8-cyclic"):
                out_m = root / f"{mode}.npy"
                proc = subprocess.run(
                    [
                        sys.executable,
                        str(HERE / "stability_stress.py"),
                        "--mode",
                        mode,
                        "--tokens",
                        "4096",
                        "--output",
                        str(out_m),
                    ],
                    cwd=root,
                    capture_output=True,
                    text=True,
                    check=True,
                )
                parsed_m = json.loads(proc.stdout)
                self.assertEqual(parsed_m["mode"], mode)
                self.assertEqual(np.load(out_m).shape, (32, 4096, 8))

            long_out = root / "longrun.npy"
            long_split = root / "longrun_frames"
            proc_long = subprocess.run(
                [
                    sys.executable,
                    str(HERE / "stability_stress.py"),
                    "--mode",
                    "longrun-cycle",
                    "--tokens",
                    "4096",
                    "--steps",
                    "10",
                    "--output",
                    str(long_out),
                    "--split-frames",
                    str(long_split),
                ],
                cwd=root,
                capture_output=True,
                text=True,
                check=True,
            )
            parsed_long = json.loads(proc_long.stdout)
            self.assertEqual(parsed_long["mode"], "longrun-cycle")
            self.assertEqual(len(list(long_split.glob("step_*.npy"))), 10)

            varbs_out = root / "varbs.npz"
            varbs_split = root / "varbs_frames"
            proc_varbs = subprocess.run(
                [
                    sys.executable,
                    str(HERE / "stability_stress.py"),
                    "--mode",
                    "varbs-cycle",
                    "--tokens",
                    "4096",
                    "--output",
                    str(varbs_out),
                    "--split-frames",
                    str(varbs_split),
                ],
                cwd=root,
                capture_output=True,
                text=True,
                check=True,
            )
            parsed_varbs = json.loads(proc_varbs.stdout)
            self.assertEqual(parsed_varbs["mode"], "varbs-cycle")
            with np.load(varbs_out) as zf:
                self.assertEqual(len(zf.files), 9)
                self.assertEqual(zf["step_07"].shape, (32, 63, 8))
            self.assertTrue((varbs_split / "manifest.json").exists())

            flap_out = root / "flap.npy"
            flap_split = root / "flap_frames"
            proc_flap = subprocess.run(
                [
                    sys.executable,
                    str(HERE / "stability_stress.py"),
                    "--mode",
                    "bypass-flap",
                    "--tokens",
                    "4096",
                    "--steps",
                    "8",
                    "--output",
                    str(flap_out),
                    "--split-frames",
                    str(flap_split),
                ],
                cwd=root,
                capture_output=True,
                text=True,
                check=True,
            )
            parsed_flap = json.loads(proc_flap.stdout)
            self.assertEqual(parsed_flap["mode"], "bypass-flap")
            self.assertEqual(len(list(flap_split.glob("step_*.npy"))), 8)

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
