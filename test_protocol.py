"""Offline regression tests. All elapsed times here are deliberately synthetic."""
import copy
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np

import analyze
import compare_on
import generate
import import_ids
import plan
import quality
import routes
import run
import verify


def fixture(root, name, mode, ms, block, time, order='native,on', wheel='a', cap=78080, alias='p90', version='1'):
    folder = root / name
    folder.mkdir()
    rec = run.RECORDS[alias]
    trial = run.trial_options(block, order if block else None, mode, .02, False, 1)
    trial['started_ns'] = time
    job = dict(nodes=[1, 2, 5, 6], case=rec['case'], mode=mode, commit=version * 40,
               protocol='2' * 64, cap=cap, image='image', route_sha256=rec['route_sha256'],
               meta_sha256=rec['meta_sha256'], frames=1, trial=trial)
    candidate = dict(source_tree=version * 40, nodes=job['nodes'], image='image', route_sha256=job['route_sha256'])
    lock = dict(files={'driver': 'd' * 64}, candidate=candidate, commit=job['commit'], capacity=cap, trial=trial, mode=mode,
                protocol=job['protocol'], meta=rec['meta_path'], route=rec['route_path'],
                inputs={rec[k + '_path']: rec[k + '_sha256'] for k in ('meta', 'route')})
    with np.load(run.ROOTS[alias] / rec['meta_path']) as meta:
        ranks = verify.fake(meta['global_counts'], meta['allocation_cpu'], mode)
    for r in ranks:
        if mode != 'on':
            r.pop('fixed_owner_dw')
        times = dict(forward=[ms / 4] * 30, backward=[ms * .75] * 30, complete=[ms] * 30)
        r.update(plan_digest='c' * 64, event_ms=times, kernel_ms=times, kernel_alignment='native_launch_after_rank_barrier',
                 replay_indices=[0] * 30, kernel_replay_indices=[0] * 30,
                 weight_grad_dtypes=dict.fromkeys(('dw1', 'dw2', 'shared_dw1', 'shared_dw2'), 'torch.bfloat16'),
                 symmetric_window_bytes=1024, output_sha256=dict.fromkeys(quality.OUTPUTS, '0' * 64))
    check = verify.gate_for(rec, mode)(ranks)
    for r in ranks:
        r['ep32_accuracy_before_warmup'] = dict(check, validated_frames=1)
    report = dict(passed=True, ep=32, ranks=ranks, trial=trial, protocol=job['protocol'], wheel_sha256=wheel * 64,
                  config=dict(run.expected_config(job), fuse_shared_and_redispatch=True),
                  source_provenance=dict(candidate, commit=job['commit']))
    raw = json.dumps(report, default=lambda val: val.tolist())
    (folder / 'report.json').write_text(raw)
    for filename, obj in [('job', job), ('source_lock', lock), ('summary', run.summarize(raw, job))]:
        (folder / (filename + '.json')).write_text(json.dumps(obj))
    (folder / 'runtime.json').write_text(json.dumps(dict(commit=job['commit'], tree=candidate['source_tree'],
                                                        wheel_sha256=wheel * 64)))
    return folder


class TestProtocol(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=run.HERE)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def export(self):
        with redirect_stdout(io.StringIO()):
            return analyze.export(self.root)

    def test_unpaired_slow_native(self):
        for j, t in enumerate([10, 20, 40]):
            fixture(self.root, f'n{j}', 'native', t, f'b{j}', 1)
            if j < 2:
                fixture(self.root, f'o{j}', 'on', t * .9, f'b{j}', 2)
        fixture(self.root, 'solo', 'on', 1, None, 3)
        tables = self.export()
        self.assertEqual(len(tables['performance']), 36)
        self.assertEqual(len(tables['comparisons']), 6)
        self.assertEqual(len(tables['cross_mode_hashes']), 16)
        self.assertEqual(len(tables['exclusions']), 2)
        for row in tables['comparisons']:
            self.assertEqual(row['blocks'], 2)
            self.assertAlmostEqual(row['delta_latency_pct'], -10)
            self.assertAlmostEqual(row['aggregate_speedup'], 10 / 9)
            self.assertIsNone(row['aggregate_ci_low'])

    def test_malformed_blocks(self):
        for block in ('duplicate', 'reverse', 'wheel', 'cap', 'failure', 'missing'):
            order = 'native,fixed,on' if block == 'missing' else 'native,on'
            fixture(self.root, block + 'a', 'native', 10, block, 2, order)
            fixture(self.root, block + 'b', 'on', 9, block, 1 if block == 'reverse' else 3, order,
                    wheel='b' if block == 'wheel' else 'a', cap=98816 if block == 'cap' else 78080)
        fixture(self.root, 'extra', 'on', 8, 'duplicate', 4)
        failed = fixture(self.root, 'failed', 'on', 8, 'failure', 4)
        (failed / 'summary.json').unlink()
        result = self.export()
        self.assertFalse(result['comparisons'])
        self.assertEqual(len(result['exclusions']), 14)

    def test_complete_three_way_blocks(self):
        for j, order in enumerate(('native,fixed,on', 'fixed,on,native', 'on,native,fixed')):
            for index, mode in enumerate(order.split(',')):
                fixture(self.root, f'{mode}{j}', mode, dict(native=12, fixed=11, on=10)[mode],
                        str(j), index + 1, order)
        rows = self.export()['comparisons']
        self.assertEqual(len(rows), 18)
        self.assertEqual({r['scope'] for r in rows}, {'whole_path', 'fixed_path', 'redistribution'})
        for r in rows:
            if r['scope'] == 'redistribution':
                self.assertAlmostEqual(r['aggregate_ci_low'], 1.1)
                self.assertAlmostEqual(r['aggregate_ci_high'], 1.1)

    def test_weighted_complete_only(self):
        rows = [dict(dict.fromkeys(analyze.GROUP, 'common'), case=k, route=sha, phase='complete',
                     baseline_mean_ms=10, candidate_mean_ms=9) for k, (_, sha) in analyze.WEIGHTS.items()]
        self.assertIsNone(next(analyze.weighted(rows[:-1]))['speedup'])
        self.assertAlmostEqual(next(analyze.weighted(rows))['speedup'], 10 / 9)
        rows[-1]['cap'] = 'other'
        self.assertTrue(all(r['speedup'] is None for r in analyze.weighted(rows)))

    def test_gate_budget(self):
        rec = run.RECORDS['p90']
        with np.load(run.REF / rec['meta_path']) as meta:
            ranks = verify.fake(meta['global_counts'], meta['allocation_cpu'], 'on')
        gate = verify.gate_for(rec, 'on')
        e = ranks[0]['fixed_owner_dw']['dw1'][0]
        for field, value in [('relative_l2', 100), ('relative_l2', .02001), ('max_abs', np.nan),
                             ('relative_l2', -1), ('nonfinite', 1), ('expert', 8)]:
            e[field] = value
            with self.assertRaises(ValueError):
                gate(ranks)
            e[field] = 0
        e['relative_l2'] = .02
        self.assertTrue(gate(ranks)['numerical_pass'])
        ranks[2]['outputs_finite'] = False
        with self.assertRaises(ValueError):
            gate(ranks)
        ranks[2]['outputs_finite'] = True
        ranks[0]['fixed_owner_dw'].pop('dw2')
        with self.assertRaises(ValueError):
            gate(ranks)

    def test_reverse_pair(self):
        frames = [dict(outputs_finite=True, bitwise_equal=dict.fromkeys(quality.OUTPUTS, True),
                       output_sha256=dict.fromkeys(quality.OUTPUTS, str(i) * 64), identity_execution=True,
                       plan_digest=i, physical_slot_counts=[], replica_copies=[], flexbal_receive_counts=[])
                  for i in range(2)]
        rev = dict(order=quality.REVERSE_ORDER, checks=copy.deepcopy(frames))
        rank = dict(rank=0, microbatch_checks=frames, reverse_pair=rev)
        quality.validate_reverse(rank, 'on', .02)
        rev['checks'][0]['plan_digest'] = 1
        with self.assertRaises(ValueError):
            quality.validate_reverse(rank, 'on', .02)
        rev['checks'][0]['plan_digest'] = 0
        rev['checks'][1]['output_sha256']['dx'] = 'x'
        with self.assertRaises(ValueError):
            quality.validate_reverse(rank, 'on', .02)

    def test_recompression(self):
        a, b = self.root / 'a.npz', self.root / 'b.npz'
        arr = np.zeros(1000)
        np.savez(a, v=arr)
        np.savez_compressed(b, v=arr)
        self.assertNotEqual(routes.sha(a), routes.sha(b))
        verify.compare_npz(a, b)
        arr[15] = 1
        np.savez_compressed(b, v=arr)
        with self.assertRaises(AssertionError):
            verify.compare_npz(a, b)

    def test_plan(self):
        primary = 'python -B run.py p50corr-on --nodes 1256 --capacity 78080'
        secondary = 'python -B run.py p90-on --nodes 1256 --capacity 78080'
        self.assertEqual(list(plan.commands('trial', 'first', '1256')), [primary])
        self.assertEqual(list(plan.commands('trial', 'check', '1256')), [primary, secondary])
        with self.assertRaises(ValueError):
            list(plan.commands('trial', 'first', '1256', 1))
        for args in [(None, 'fixed,on', 'fixed', .02, False, 1), ('x', None, 'on', .02, False, 1),
                     ('x', 'on,on', 'on', .02, False, 1), (None, None, 'on', .02, True, 1),
                     (None, None, 'on', float('nan'), False, 1)]:
            with self.assertRaises(ValueError):
                run.trial_options(*args)

    def test_daily_capacity(self):
        rec = run.RECORDS['p50']
        self.assertEqual(run.resolve_capacity(rec), 78080)
        self.assertEqual(run.resolve_capacity(run.RECORDS['p90']), 78080)
        self.assertEqual(run.resolve_capacity(rec, 57088), 57088)
        for bad in (0, 56832, 78081):
            with self.assertRaises(ValueError):
                run.resolve_capacity(rec, bad)
        for alias in run.CORE:
            if alias not in ('p50', 'p90'):
                other = run.RECORDS[alias]
                self.assertEqual(run.resolve_capacity(other), int(other['native_capacity']))

    def test_on_comparison(self):
        a = fixture(self.root, 'base', 'on', 10, None, 1, alias='p50')
        b = fixture(self.root, 'candidate', 'on', 9, None, 2, alias='p50', version='2', wheel='b')
        x, y, rows = compare_on.compare(a, b)
        self.assertNotEqual(x['commit'], y['commit'])
        self.assertEqual(len(rows), 6)
        self.assertAlmostEqual(rows[-1]['delta_us'], -1000)
        self.assertAlmostEqual(rows[-1]['speedup'], 10 / 9)
        with redirect_stdout(io.StringIO()):
            compare_on.display(x, y, rows)
        with self.assertRaises(ValueError):
            compare_on.compare(a, a)
        for name, alias, cap in [('capacity', 'p50', 57088), ('case', 'p90', 78080)]:
            other = fixture(self.root, name, 'on', 8, None, 3, alias=alias, cap=cap)
            with self.assertRaisesRegex(ValueError, name[:3]):
                compare_on.compare(a, other)

    def test_calibrated(self):
        self.assertEqual(run.resolve_capacity(run.check_inputs('p50corr')), 78080)
        self.assertTrue(verify.calibrated_profile())
        base = fixture(self.root, 'base', 'on', 10, None, 1, alias='p50corr')
        candidate = fixture(self.root, 'candidate', 'on', 9, None, 2, alias='p50corr', version='2', wheel='b')
        self.assertEqual(len(compare_on.compare(base, candidate)[2]), 6)
        legacy = fixture(self.root, 'legacy', 'on', 9, None, 3, alias='p50')
        with self.assertRaisesRegex(ValueError, 'case'):
            compare_on.compare(base, legacy)

    def test_on_drift(self):
        a = fixture(self.root, 'base', 'on', 10, None, 1, alias='p50')
        b = fixture(self.root, 'candidate', 'on', 9, None, 2, alias='p50')
        for name, mutate in [
            ('job', lambda d: d.update(timer=True)),
            ('job', lambda d: d.update(probe_only=True)),
            ('source_lock', lambda d: d['files'].update(driver='f' * 64)),
            ('runtime', lambda d: d.update(wheel_sha256='f' * 64)),
            ('report', lambda d: d['config'].update(flexbal_planner='greedy')),
            ('report', lambda d: d['config'].update(flexbal_locality_quota=True)),
            ('report', lambda d: d['ranks'][4]['output_sha256'].update(dx='f' * 64)),
            ('report', lambda d: d['ranks'][0].update(plan_digest='f' * 64)),
            ('report', lambda d: d['ranks'][0].update(physical_slot_counts=[0] * 16))]:
            path = b / (name + '.json')
            raw = path.read_bytes()
            data = json.loads(raw)
            mutate(data)
            path.write_text(json.dumps(data))
            with self.assertRaises((ValueError, AssertionError)):
                compare_on.compare(a, b)
            path.write_bytes(raw)

    def test_panel_batches(self):
        # Exercise the full schedule even in a fresh checkout without extensions.
        panel = [s['alias'] for s in plan.SPECS if s['weight']]
        self.assertEqual(len(panel), 48)
        self.assertFalse({'p50', 'p90'} & set(panel))
        records = {name: dict(native_capacity='78080') for name in panel}
        records[panel[-1]] = dict(native_capacity='107008')
        with patch.dict(run.RECORDS, records), patch.dict(run.CASES, {k: 'extra_' + k for k in panel}):
            full = list(plan.commands('final', 'panel', '1256'))
            chunks = [list(plan.commands('final', 'panel', '1256', i)) for i in range(1, 25)]
            self.assertTrue(all(len(chunk) == 8 for chunk in chunks))
            self.assertEqual([cmd for chunk in chunks for cmd in chunk], full)
            self.assertTrue(all('--capacity 107008' in cmd for cmd in full))
            for i in (0, 25):
                with self.assertRaises(ValueError):
                    list(plan.commands('final', 'panel', '1256', i))

    def test_trace_preserves_ids(self):
        path = self.root / 'one.npy'
        ids = np.load(run.REF / run.RECORDS['p90']['route_path'])
        np.save(path, ids)
        index = self.root / 'index.csv'
        row = dict(file=path.name, step=6, microbatch=2, layer=4, sha256=routes.sha(path))
        generate.write(index, [row])
        with redirect_stdout(io.StringIO()):
            import_ids.build(index, self.root / 'ok')
        self.assertTrue(np.array_equal(ids, np.load(self.root / 'ok/routes/trace00000.npy')))
        ids[0, 0, 0] = ids[0, 0, 1]
        np.save(path, ids)
        with self.assertRaises(ValueError):
            import_ids.build(index, self.root / 'bad')
        generate.write(index, [dict(row, sha256=routes.sha(path))])
        with self.assertRaises(AssertionError):
            import_ids.build(index, self.root / 'bad')


if __name__ == '__main__':
    unittest.main()
