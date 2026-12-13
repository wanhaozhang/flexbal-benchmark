"""Small audited adaptation of the pinned upstream validation driver.

No operator/kernel monkey patches. __file__ stays at the upstream test path,
so its reference imports resolve against the frozen DeepEP checkout.
"""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DRIVER = 'experiments/megamoe/tests/w8a8/run_flexbal_training.py'


def adapted_source(repo):
    lock = json.loads((ROOT / 'source_lock.json').read_text())
    path = Path(repo) / DRIVER
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != lock['files'][DRIVER]:
        raise RuntimeError('Upstream driver differs from source_lock.json')
    source = raw.decode('utf-8')
    before = '            shared_precision=args.shared_precision,\n'
    after = before + '''            # Benchmark fix: the reference hooks also use 2D shared weights.
            shared_weight_quant=("2d" if args.flexbal and args.fuse_shared_and_redispatch
                                 and args.shared_precision == "mxfp8"
                                 and args.weight_quant == "2d" else "1d"),
'''
    prepare = '        prepared_weights = prepare_w8a8_weights(w1, w2, weight_quant=args.weight_quant)\n'
    prepared = '''        prepared_weights = prepare_w8a8_weights(
            w1, w2, weight_quant=args.weight_quant,
            shared_weights=(shared_weights if args.flexbal and args.fuse_shared_and_redispatch
                            and args.shared_precision == "mxfp8" and args.weight_quant == "2d" else None),
        )
'''
    specs = '            check["output_sha256"] = {name: digest(value) for name, value in values.items()}\n'
    specs += '''            def finite_output(value):
                if not value.is_floating_point():
                    return True
                return all(torch.isfinite(chunk.cpu().float()).all().item()
                           for chunk in value.detach().reshape(-1).split(1 << 20))
            check["outputs_finite"] = all(finite_output(value) for value in values.values())
            check["output_tensor_specs"] = {
                name: {"dtype": str(value.dtype), "shape": list(value.shape)}
                for name, value in values.items()
            }
'''
    snapshot = '''                    snapshot_names = (names[0], "counts", *names[1:])
                    values = dict(zip(snapshot_names, (y, counts, *bench_backward(y)), strict=True))
                    return (
                        {name: digest(value) for name, value in values.items()},
                        {name: {"dtype": str(value.dtype), "shape": list(value.shape)}
                         for name, value in values.items()},
                    )
'''
    timer_report = '''                report["timer_exact"] = plain == timed
                report["output_sha256"], report["output_tensor_specs"] = timed
                if args.flexbal:
                    report["plan_digest"] = op.last_plan.snapshot.digest
'''
    checkout_prepend = '    sys.path.insert(0, str(test_dir.parents[2]))\n'
    checkout_append = '    sys.path.append(str(test_dir.parents[2]))\n'
    for old, new in ((checkout_prepend, checkout_append), (before, after), (prepare, prepared),
                     ('                weight_quant=reference_weight_quant,\n',
                      '                weight_quant=reference_weight_quant, weight_grad_dtype=grad_dtype,\n'),
                     ('weight_quant=reference_weight_quant)\n                check["fixed_owner_dw"]',
                      'weight_quant=reference_weight_quant, weight_grad_dtype=grad_dtype)\n                check["fixed_owner_dw"]'),
                     ('            check["output_sha256"] = {name: digest(value) for name, value in values.items()}\n', specs),
                     ('                names = {"forward": "mega_moe_w8a8_training_forward", "backward": "mega_moe_w8a8_backward"}\n',
                      '                kernel_names = {"forward": "mega_moe_w8a8_training_forward", "backward": "mega_moe_w8a8_backward"}\n'),
                     ('                    bench_forward, bench_backward, names, args, args.output / f"rank_{rank}_profiler.json", report_group\n',
                      '                    bench_forward, bench_backward, kernel_names, args, args.output / f"rank_{rank}_profiler.json", report_group\n'),
                     ('                    return tuple(digest(t) for t in (y, counts, *bench_backward(y)))\n', snapshot),
                     ('                report["timer_exact"] = plain == timed\n', timer_report),
                     ('                capture.export(args.output / "timer")\n',
                      '                capture.export(args.output / "timer", parse=False)\n'),
                     ('''            if args.timer and world == 8:
                from experiments.megamoe.tests.w8a8.merge_rank_traces import export
                export(args.output / "timer", expect_planner=args.flexbal)
''', '')):
        if source.count(old) != 1:
            raise RuntimeError(f'Unexpected upstream driver near {old.strip()}; review adapter')
        source = source.replace(old, new)
    provenance = dict(lock['candidate'], commit=lock['commit'])
    report_anchor = '            (args.output / "report.json").write_text('
    if source.count(report_anchor) != 1:
        raise RuntimeError('Unexpected frozen report writer')
    source = source.replace(report_anchor,
                            f'            output["source_provenance"] = {provenance!r}\n'
                            + report_anchor)
    gate_anchor = '        del inputs\n        if args.kernel_benchmark:\n'
    assert source.count(gate_anchor) == 1
    source = source.replace(gate_anchor, f"        _trial = {lock['trial']!r}\n" + (ROOT / "gate.txt").read_text() + gate_anchor)
    # Keep the raw events if the separate profiler capture or parsing fails.
    anchor = '            report["event_ms"] = samples\n'
    assert source.count(anchor) == 1
    source = source.replace(anchor,anchor+'''            (args.output / f"rank_{rank}_events.json").write_text(json.dumps(samples))
''')
    # Check each full F+B before the next frame so activation memory stays O(1).
    start=source.index("            pending = []\n            for mb in range(n_batches):")
    end=source.index("            inputs, x, p, dy, leaves = original",start)
    reverse = """
            pending, reverse_checks, order = [], [{}, {}], []
            for mb in (0, 1):
                inputs = dict(original[0])
                inputs["ids"] = route_batches[mb].flatten(0, 1)
                y, counts = forward(with_counts=True, microbatch=mb)
                pending.append((mb, y, counts, op.last_plan if args.flexbal else None, inputs))
                order.append(f"F{mb+1}")
            while pending:
                mb, y, counts, placement, inputs = pending.pop()
                gradients = get_gradients(y, leaves, dy)
                order.append(f"B{mb+1}")
                actual = dict(zip(names, (y, *gradients), strict=True), counts=counts)
                check_microbatch(actual, placement, reverse_checks[mb])
                del y, counts, gradients, actual, placement
            report["reverse_pair"] = dict(order=order, checks=reverse_checks)
""" if lock['trial']['reverse_pair'] else ""
    source=source[:start]+"""            if args.reverse_check or args.microbatches or n_batches not in (1,5):
                raise ValueError("V2 supports one or five sequential F+B routes only")
            checks = [{} for _ in range(n_batches)]
            for mb in range(n_batches):
                inputs = dict(original[0])
                inputs["ids"] = route_batches[mb].flatten(0, 1)
                y, counts = forward(with_counts=True, microbatch=mb)
                placement = op.last_plan if args.flexbal else None
                gradients = get_gradients(y, leaves, dy)
                actual = dict(zip(names, (y, *gradients), strict=True), counts=counts)
                check_microbatch(actual, placement, checks[mb])
                del y, counts, gradients, actual, placement
"""+reverse+source[end:]
    # Record the actual routing indices used in the ordinary and profiler loops.
    for old,new in [
        ('        def step(with_counts=False):\n            y, counts = forward(with_counts)',"""        replay_log = []
        def next_frame():
            i = (len(replay_log) - args.warmup) % len(local_routes)
            replay_log.append(i)
            return i

        def step(with_counts=False):
            y, counts = forward(with_counts, microbatch=next_frame())"""),
        ('                start.record()\n                y, _ = forward()\n                mid.record()',"""                frame = next_frame()
                start.record()
                y, _ = forward(microbatch=frame)
                mid.record()"""),
        ('            with aligned_native_launches(op, report_group):',"""            report["replay_indices"] = replay_log[args.warmup:]
            replay_log.clear()
            with aligned_native_launches(op, report_group):"""),
        ('            report["kernel_alignment"] = "native_launch_after_rank_barrier"',"""            report["kernel_replay_indices"] = replay_log[args.warmup:]
            report["kernel_alignment"] = "native_launch_after_rank_barrier" """)]:
        if source.count(old)!=1: raise RuntimeError('V2 driver drift: '+old)
        source=source.replace(old,new)
    source=source.replace('            output["source_provenance"] = ','            output["wheel_sha256"] = json.loads((args.output / "runtime.json").read_bytes())["wheel_sha256"]\n            output["source_provenance"] = ')
    source = source.replace(report_anchor, f"            output['trial'] = {lock['trial']!r}\n"
                            + f"            output['protocol'] = {lock['protocol']!r}\n" + report_anchor)
    return path, source


def run(repo):
    path, source = adapted_source(repo)
    exec(compile(source, str(path), 'exec'), {'__name__': '__main__', '__file__': str(path)})
