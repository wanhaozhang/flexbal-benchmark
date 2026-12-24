"""Regression tests for the source-rank hotspot route generator."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

import source_hotspot as sh

HERE = Path(__file__).resolve().parent


def synthetic_route(tokens):
    """Uniform, unique-within-row [32, tokens, 8] int32 route without repetition issues."""
    rng = np.random.default_rng(1234)
    assert tokens % 32 == 0
    blocks = np.stack([rng.permutation(256) for _ in range(32)]).astype(np.int32).reshape(32, 32, 8)
    route = np.tile(blocks, (1, tokens // 32, 1))
    assert route.shape == (32, tokens, 8) and route.dtype == np.int32
    assert np.all(np.diff(np.sort(route, axis=2), axis=2) > 0)
    return route


class TestSourceHotspot(unittest.TestCase):
    def test_build_preserves_invariants_and_skews(self):
        for tokens in (4096, 8192):
            with self.subTest(tokens=tokens):
                route = synthetic_route(tokens)
                hot = set(range(8))
                result = sh.build_hotspot(route, hot, 20261224)
                self.assertEqual(result.shape, route.shape)
                self.assertEqual(result.dtype, np.int32)
                self.assertTrue(result.flags.c_contiguous)
                self.assertEqual(int(result.min()), int(route.min()))
                self.assertEqual(int(result.max()), int(route.max()))
                self.assertTrue(np.all(np.diff(np.sort(result, axis=2), axis=2) > 0))
                np.testing.assert_array_equal(
                    np.bincount(route.reshape(-1), minlength=256),
                    np.bincount(result.reshape(-1), minlength=256),
                )
                np.testing.assert_array_equal(sh.row_keys(route), sh.row_keys(result))
                # Every hot row is packed before every cold row.
                mask_before = np.isin(route, list(hot)).any(axis=2)
                mask_after = np.isin(result, list(hot)).any(axis=2)
                hot_total = int(mask_before.sum())
                self.assertEqual(int(mask_after.sum()), hot_total)
                flat = mask_after.reshape(-1)
                self.assertTrue(flat[:hot_total].all())
                self.assertFalse(flat[hot_total:].any())
                # Determinism and seed sensitivity.
                again = sh.build_hotspot(route, hot, 20261224)
                np.testing.assert_array_equal(result, again)
                other = sh.build_hotspot(route, hot, 20261225)
                self.assertFalse(np.array_equal(result, other))
                # Report counts token rows, kept backwards-compatible entries too.
                data = sh.report(result, hot)
                expected = [0] * 32
                full, rest = divmod(hot_total, tokens)
                expected[:full] = [tokens] * full
                if rest and full < 32:
                    expected[full] = rest
                self.assertEqual(data["hot_rows_by_source_rank"], expected)
                self.assertEqual(data["hot_rows_total"], hot_total)
                entries = [
                    int(np.isin(result[rank], list(hot)).sum()) for rank in range(32)
                ]
                self.assertEqual(data["hot_expert_entries_by_source_rank"], entries)
                self.assertEqual(data["hot_expert_entries_peak"], max(entries))
                self.assertEqual(data["hot_rank_peak"], max(expected))
                self.assertEqual(data["hot_rank_mean"], sum(expected) / 32)
                self.assertEqual(len(data["global_expert_histogram"]), 256)
                self.assertEqual(
                    data["global_expert_histogram"],
                    np.bincount(result.reshape(-1), minlength=256).tolist(),
                )

    def test_validation_rejects_bad_routes(self):
        good = synthetic_route(64)
        cases = [
            good[:, :, :7],                       # wrong TopK
            good[:16],                            # wrong rank count
            good.reshape(-1, 8),                  # 2-D input
            good.astype(np.float32),              # float dtype
            good.astype(np.bool_),                # bool dtype
            good + 256,                           # out of range high
            (good - 256).astype(np.int32),        # out of range low
            np.zeros((32, 64, 8), dtype=np.int32),  # duplicate IDs
        ]
        for route in cases:
            with self.subTest(shape=route.shape, dtype=route.dtype):
                with self.assertRaises(ValueError):
                    sh.validate_route(route)
        with self.assertRaises(ValueError):
            sh.validate_route(np.zeros((32, 0, 8), dtype=np.int32))

    def test_validation_rejects_bad_hot_experts(self):
        route = synthetic_route(64)
        for hot in (set(), {-1}, {256}, {999}, {1.5}, {True}):
            with self.subTest(hot=hot):
                with self.assertRaises(ValueError):
                    sh.validate_hot_experts(hot)
                with self.assertRaises(ValueError):
                    sh.build_hotspot(route, hot, 1)
        for text in ("", ",", "abc", "1,,x"):
            with self.subTest(text=text):
                with self.assertRaises(ValueError):
                    sh.parse_hot_experts(text)
        self.assertEqual(sh.parse_hot_experts("0, 7, 7"), {0, 7})

    def test_absent_hot_expert_does_not_silently_shuffle(self):
        starts = np.broadcast_to(np.arange(8), (64, 8))
        route = np.stack([(8 + starts) for _ in range(32)]).astype(np.int32)
        assert route.shape == (32, 64, 8) and route.dtype == np.int32
        self.assertEqual(int(route.min()), 8)
        self.assertEqual(int(route.max()), 15)
        self.assertTrue(np.all(np.diff(np.sort(route, axis=2), axis=2) > 0))
        with self.assertRaises(ValueError):
            sh.build_hotspot(route, set(range(8)), 20261224)
        with self.assertRaises(ValueError):
            sh.build_hotspot(route, {200}, 20261224)

    def test_load_route_rejects_archive_and_accepts_npy(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            route = synthetic_route(64)
            path = root / "route.npy"
            np.save(path, route)
            loaded = sh.load_route(path)
            np.testing.assert_array_equal(loaded, route)
            self.assertEqual(loaded.dtype, np.int32)
            archive = root / "route.npz"
            np.savez(archive, routes=route)
            with self.assertRaises(ValueError):
                sh.load_route(archive)

    def test_cli_generates_reproducible_route_and_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            route = synthetic_route(4096)
            source = root / "input.npy"
            np.save(source, route)
            outputs = []
            for tag in ("a", "b"):
                output = root / f"hotspot-{tag}.npy"
                report = root / f"hotspot-{tag}.json"
                proc = subprocess.run(
                    [sys.executable, str(HERE / "source_hotspot.py"),
                     "--input", str(source), "--output", str(output),
                     "--report", str(report), "--hot-experts", "0,1,2,3,4,5,6,7",
                     "--seed", "20261224"],
                    cwd=root, capture_output=True, text=True, check=True,
                )
                outputs.append(output)
                printed = json.loads(proc.stdout)
                saved = json.loads(report.read_text())
                self.assertEqual(saved, printed)
                self.assertEqual(saved["input"], str(source))
                self.assertEqual(saved["output"], str(output))
                self.assertEqual(saved["ranks"], 32)
                self.assertEqual(saved["tokens_per_rank"], 4096)
                self.assertEqual(saved["topk"], 8)
                self.assertEqual(saved["hot_experts"], list(range(8)))
            np.testing.assert_array_equal(np.load(outputs[0]), np.load(outputs[1]))
            # CLI must fail instead of writing a silently shuffled route.
            bad = root / "bad.npy"
            proc = subprocess.run(
                [sys.executable, str(HERE / "source_hotspot.py"),
                 "--input", str(source), "--output", str(bad),
                 "--hot-experts", "256"],
                cwd=root, capture_output=True, text=True,
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertFalse(bad.exists())


if __name__ == "__main__":
    unittest.main()
