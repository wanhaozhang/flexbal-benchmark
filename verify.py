"""Offline tests for the data, actual gate, packing, driver rotation and report reader. No SSH."""
from pathlib import Path
import csv, json, tempfile, textwrap, io, tarfile, copy, sys, argparse
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import quality, zipfile, topology, extras, p50_corr
import build,driver_adapter as ad,run,routes as b,generate,analyze
P=run.HERE
assert __debug__
def rejects(f):
    try:f()
    except (ValueError,RuntimeError,AssertionError):return
    raise AssertionError('negative test accepted')
def gate_for(rec,mode,historical=False):
    t=(P/'gate.txt').read_text()
    env={'_trial':dict(dw_rtol=quality.DEFAULT_DW_RTOL,historical=historical),'args':SimpleNamespace(routes=run.ROOTS[rec['alias']]/rec['route_path'],flexbal=mode!='native',flexbal_fixed_owner=mode=='fixed')}
    exec(textwrap.dedent(t[t.index('            def _short_validate'):t.index('            _checks =')]),env)
    return env['_short_validate']
def fake(v,alloc,mode):
    alloc=alloc.copy()
    if mode!='on':
        alloc[:]=0;alloc[np.arange(256),np.arange(256)//8]=v
    copies=np.full((32,8),-1)
    records=[]
    for j in range(32):
        other=np.where((alloc[:,j]>0)&(np.arange(256)//8!=j))[0];copies[j,:len(other)]=other
        counts=list(alloc[j*8:j*8+8,j])+list(alloc[other,j])+[0]*(8-len(other))
        records.append(dict(rank=j,physical_slot_counts=counts,flexbal_receive_counts=alloc.sum(0),udma_stages=31,
          replica_copies=copies,identity_execution=len(other)==0,bitwise_equal=dict.fromkeys('y counts dx dtopk_weights dw1 dw2 shared_dw1 shared_dw2'.split(),True),
          outputs_finite=True, fixed_owner_dw={name:[dict(expert=e,relative_l2=0,nonfinite=0,max_abs=0)
          for e in range(8*j,8*j+8)] for name in ('dw1','dw2')}))
    return records
def ordered(a):return np.sort(a.reshape(-1,8).copy().view('V32').ravel())
def dataset():
    rows=list(csv.DictReader((run.REF/'frames.csv').open(encoding='utf-8-sig')))
    assert len(rows)==34 and len(run.CORE)==22
    for alias in run.CORE:
        rec=run.check_inputs(alias);n=int(rec['frames'])
        ids=np.load(run.REF/rec['route_path']); assert ids.shape==((32,4096,8) if n==1 else (5,32,4096,8))
        if alias.startswith(('random','cluster')):
            assert np.array_equal(ordered(ids),ordered(np.load(run.REF/('routes/dev_p'+alias[-2:]+'.npy'))))
        with np.load(run.REF/rec['meta_path']) as meta:
            snapshots=[r for r in rows if r['alias']==alias]
            assert len(snapshots)==n
            assert int(rec['native_capacity'])==max(int(r['native_capacity']) for r in snapshots)
            for i,u in enumerate(ids.reshape(n,32,4096,8)):
                r=snapshots[i]
                def get(k):return meta[k][i] if n>1 else meta[k]
                c=b.count_routes(u,4096);v=c.sum(0)
                recipe=generate.tags[rec['case']]
                assert recipe['sha']==rec['route_sha256']
                assert np.array_equal(v,recipe['frames'][i]['counts'])
                if r['projection']=='peak':
                    parent=generate.tags['dev_p'+alias[-2:]]['frames'][0]['counts']
                    assert np.array_equal(v.reshape(32,8).sum(1),np.array(parent).reshape(32,8).sum(1))
                assert np.array_equal(v,get('global_counts')) and np.array_equal(c,get('source_counts'))
                a,_=b.moon(v,4096)
                assert np.array_equal(a,get('allocation_cpu')) and np.array_equal(a.sum(1),v)
                assert np.array_equal(get('peer_rows_off'),c.reshape(32,32,8).sum(2))
                assert np.array_equal(get('peer_rows_on_cpu'),b.traffic(c,a))
                if (P/('anchor_'+rec['case']+'.npy')).exists():
                    assert np.array_equal(a,np.load(P/('anchor_'+rec['case']+'.npy')))
                for mode in run.MODES:
                    gate=gate_for(rec,mode);ranks=fake(v,a,mode)
                    assert gate(ranks,i)['numerical_pass']
                    ranks[1]['bitwise_equal']['dx']=False
                    rejects(lambda:gate(ranks,i))
                    if mode!='native':
                        ranks[1]['bitwise_equal']['dx']=True;ranks[1]['physical_slot_counts'][0]+=1
                        rejects(lambda:gate(ranks,i))
    return dict(cases=22,frames=34,mode_frame_checks=102,negative_gate_checks=170)
def daily_profile():
    rec = run.check_inputs('p50')
    assert rec['route_sha256'] == '9546c3e8ef3f17e33fd5453b162ab821363b01e3fe6fd4526a214565de3ebac1'
    with np.load(run.REF / rec['meta_path']) as meta:
        src = meta['source_counts']
        a = meta['allocation_cpu']
        home = a[np.arange(256), np.arange(256) // 8]
        assert np.count_nonzero(src) == 8192 and np.ptp(src, axis=0).max() == 1
        assert a.sum(0).max() == 32928 and a.max() == 15621
        assert int(home[home > 0].min()) == 387
        peers = {}
        for alias in ('p50', 'random50', 'cluster50'):
            with np.load(run.REF / run.RECORDS[alias]['meta_path']) as other:
                np.testing.assert_array_equal(other['allocation_cpu'], a)
                peers[alias] = int(other['peer_rows_on_cpu'].max())
        assert peers == dict(p50=1030, random50=1107, cluster50=4337)
        return dict(source_spread_max=1, min_active_home_rows=387, max_rank_pair_rows=peers,
                    default_capacity=run.resolve_capacity(rec))


def calibrated_profile():
    if 'p50corr' not in run.CASES:
        raise SystemExit('Generate the calibrated input once with python -B p50_corr.py')
    rec = run.check_inputs('p50corr')
    assert run.resolve_capacity(rec) == 78080
    base = np.load(run.REF / run.RECORDS['p50']['route_path'])
    ids = np.load(p50_corr.ROOT / rec['route_path'])
    stats = p50_corr.profile(base, ids)
    assert 1300 <= stats['peak'] <= 1500 and .08 <= stats['cv'] <= .11
    assert 2.1 <= stats['adj'] <= 2.4 and .38 <= stats['adj3'] <= .45
    with np.load(p50_corr.ROOT / rec['meta_path']) as meta:
        for mode in run.MODES:
            gate = gate_for(rec, mode)
            ranks = fake(meta['global_counts'], meta['allocation_cpu'], mode)
            assert gate(ranks)['numerical_pass']
            ranks[0]['bitwise_equal']['dx'] = False
            rejects(lambda: gate(ranks))
    return stats


def packing():
    aliases = ['p50corr','p50','p90','cluster90','shift'] + (['rotate90'] if 'rotate90' in run.CASES else [])
    for alias in aliases:
        with tempfile.TemporaryDirectory(dir=P) as folder,patch.object(run,'run') as upload:
            d=Path(folder);a=dict(case=run.CASES[alias],nodes=[1,2,5,6],mode='on',commit=build.git('rev-parse','HEAD'),folder='/dummy',probe_only=True)
            a['trial'] = run.trial_options(None, None, 'on', .02, alias == 'shift', int(run.RECORDS[alias]['frames']))
            run.prepare(a,{i:dict(uid=1,gid=1) for i in a['nodes']},d)
            with tarfile.open(fileobj=io.BytesIO(upload.call_args.kwargs['input']),mode='r:gz') as tar:
                for member in tar:
                    dst=d/member.name;dst.parent.mkdir(exist_ok=True)
                    dst.write_bytes(tar.extractfile(member).read())
            lock=json.loads((d/'source_lock.json').read_bytes())
            if alias in ('p50corr', 'p50', 'p90'):
                assert a['cap'] == lock['capacity'] == 78080
            assert all(b.sha(d/k)==h for k,h in lock['inputs'].items())
            if alias in ('p50', 'p50corr'):
                ref = d / 'results' / 'base'
                ref.mkdir(parents=True)
                (ref / 'job.json').write_bytes((d / 'job.json').read_bytes())
                (d / 'launch.sh').write_bytes((P / 'launch.sh').read_bytes())
                timer = dict(a, timer=True, reference='base')
                with patch.object(run, 'HERE', d):
                    run.prepare(timer, {i: dict(uid=1, gid=1) for i in timer['nodes']}, d)
                timer_lock = json.loads((d / 'source_lock.json').read_bytes())
                assert timer_lock['capacity'] == lock['capacity']
                assert timer_lock['protocol'] == lock['protocol']
                assert 'timer.enabled' in timer_lock['inputs']
                assert 'timer.enabled' not in lock['inputs']
            with patch.object(ad,'ROOT',d):
                f,s=ad.adapted_source(run.REPO);compile(s,str(f),'exec')
                assert s.index('EP{world}_ACCURACY_PASS_BEFORE_WARMUP') < s.index('            for _ in range(args.warmup):')
                assert 'y, _ = forward(microbatch=frame)' in s and 'forward(with_counts, microbatch=next_frame())' in s
                assert 'output["wheel_sha256"]' in s
                assert ('report["reverse_pair"]' in s) == (alias == 'shift')
                if alias == 'shift':
                    exercise_reverse(s)
                seq=textwrap.dedent(s[s.index('        replay_log = []'):s.index('        def step(with_counts=False):')])
                env=dict(args=SimpleNamespace(warmup=5),local_routes=range(a['frames']))
                exec(seq,env)
                for _ in range(2):
                    assert [env['next_frame']() for j in range(35)][5:]==[j%a['frames'] for j in range(30)]
                    env['replay_log'].clear()
    return dict(p50_timer_pack=True,pack_and_compile=len(aliases),driver_cycle_tests=len(aliases)*2,reverse_schedule=True)


def exercise_reverse(source):
    start = source.index('            pending, reverse_checks, order =')
    snippet = textwrap.dedent(source[start:source.index('            inputs, x, p, dy, leaves = original', start)])
    calls = []
    op = SimpleNamespace()
    def forward(with_counts, microbatch):
        calls.append(('F', microbatch))
        op.last_plan = microbatch
        return microbatch, microbatch
    def backward(y, leaves, dy):
        calls.append(('B', y))
        return (y,)
    def check(actual, placement, target):
        assert placement == actual['y'] == actual['dx'] == actual['counts'] == env['inputs']['ids']
        target['frame'] = placement
    env = dict(original=({},), route_batches=[SimpleNamespace(flatten=lambda *args,i=i:i) for i in range(2)],
               args=SimpleNamespace(flexbal=True), op=op, forward=forward, report={}, names=('y','dx'),
               check_microbatch=check, get_gradients=backward, dy=None, leaves=None)
    exec(snippet, env)
    assert calls == [('F',0),('F',1),('B',1),('B',0)]
    assert env['report']['reverse_pair'] == dict(order=quality.REVERSE_ORDER, checks=[{'frame':0},{'frame':1}])


def compare_npz(left, right):
    with zipfile.ZipFile(left) as a, zipfile.ZipFile(right) as bfile:
        names = a.namelist()
        assert len(set(names)) == len(names) == len(bfile.namelist()) and set(names) == set(bfile.namelist())
        for name in names:
            assert a.read(name) == bfile.read(name), (left, name)


def manifest(root):
    expected = {'manifest.csv','frames.csv'}
    checks = [row.split() for row in (root/'inputs.sha256').read_text().splitlines()]
    assert len(checks) == 2 and {f for h,f in checks} == expected
    assert all(b.sha(root/f) == h for h,f in checks)
    with (root/'manifest.csv').open(encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        assert b.sha(root/row['route_path']) == row['route_sha256']
        assert b.sha(root/row['meta_path']) == row.pop('meta_sha256')
    return rows


def compare_rebuild(frozen, rebuilt):
    def files(root):
        return {p.relative_to(root) for p in root.rglob('*') if p.is_file()}
    assert files(frozen) == files(rebuilt)
    assert manifest(frozen) == manifest(rebuilt)
    for f in files(frozen):
        if f.suffix == '.npz':
            compare_npz(frozen/f, rebuilt/f)
        elif f.name not in ('inputs.sha256','manifest.csv'):
            assert b.sha(frozen/f) == b.sha(rebuilt/f), f


def extension_checks():
    rows = topology.audit()
    by_alias = {r['alias']: r for r in rows}
    if 'local90' not in by_alias:
        return dict(audited_frames=len(rows))
    recipes = [r for r in extras.SPECS if r['weight']]
    assert len(recipes) == 48 and sum(r['weight'] for r in recipes) == 15200
    assert all(r['alias'] in by_alias for r in recipes)
    assert (by_alias['local90']['on_max_directed_node_pair'], by_alias['rotate90']['on_max_directed_node_pair']) == (59152,108325)
    assert by_alias['maxout']['max_owner_cross_replicas'] == 8
    assert by_alias['edge0']['replicas'] == 0 and by_alias['edge1']['replicas'] == 22
    def ids(alias):
        return np.load(run.ROOTS[alias]/run.RECORDS[alias]['route_path'])
    assert (ids('edge0') != ids('edge1')).sum() == 1
    assert np.array_equal(np.roll(ids('local90'), 8, axis=0), ids('rotate90'))
    for alias, ref in [('co90','p90'), ('order90','p90'), ('clshuffle','cluster90')]:
        assert np.array_equal(b.count_routes(ids(alias),4096),b.count_routes(ids(ref),4096))
    with (P/'docs/topology.csv').open(encoding='utf-8-sig') as file:
        expected = {(r['alias'], r['frame']): r for r in csv.DictReader(file)}
    for row in rows:
        if row['alias'] in run.CORE or run.ROOTS[row['alias']] == P/'extensions':
            assert {k:str(v) for k,v in row.items()} == expected[row['alias'],str(row['frame'])], row['alias']
    return dict(audited_frames=len(rows), sample_weight=15200)

def archived(folder):
    p=Path(folder)
    a=json.loads((p/'job.json').read_bytes());assert a['case']=='dev_p90' and a['mode']=='on'
    raw=(p/'report.json').read_bytes();archive=json.loads(raw)
    gate=gate_for(run.RECORDS['p90'],'on',historical=True);assert gate(archive['ranks'])['device_plan_matches_cpu']
    summary=run.summarize(raw,a)
    previous=json.loads((p/'summary.json').read_bytes())
    for boundary in ['event_ms','kernel_ms']:
        for phase in ['forward','backward','complete']:
            for k in ['p50_ms','p95_ms','mfu_pct']:
                assert abs(summary[boundary][phase][k]-previous[boundary][phase][k])<1e-8
    # Exercise V2 metadata and reject bad order, token hash and plan before summary.
    a.update(protocol='test',route_sha256=run.RECORDS['p90']['route_sha256'])
    archive['wheel_sha256']='0'*64
    for t in archive['ranks']:
        t['ep32_accuracy_before_warmup']['validated_frames']=1
        t['replay_indices']=t['kernel_replay_indices']=[0]*30
    run.summarize(json.dumps(archive),a)
    rejects(lambda:run.summarize(json.dumps(archive),dict(a,route_sha256='wrong')))
    archive['ranks'][1]['replay_indices'][2]=1
    rejects(lambda:run.summarize(json.dumps(archive),a))
    return dict(archive_check_only=p.name,metrics_reproduced=18)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--archive',type=Path);ap.add_argument('--rebuild',action='store_true')
    ap.add_argument('--v1', type=Path, help='Optional V1 root to regenerate external cases')
    ap.add_argument('--archive-inputs', type=Path, help='Optional local 78-input ZIP for external cases')
    args=ap.parse_args()
    for f in P.glob('*.py'):compile(f.read_bytes(),str(f),'exec')
    result=dict(cpu_only=True,p50=daily_profile(),p50corr=calibrated_profile(),manifest=b.sha(run.REF/'manifest.csv'),**dataset(),**extension_checks())
    result['total_cases'] = len(run.CASES)
    if (run.REPO/'.git').exists():
        result.update(operator=build.git('rev-parse','HEAD'),**packing())
    else: result['operator_adapter']='skipped: supply DeepEP checkout in repo/'
    if args.archive:result.update(archived(args.archive))
    if args.rebuild:
        with tempfile.TemporaryDirectory(dir=P) as d:
            root=Path(d)/'check';generate.build(root)
            compare_rebuild(run.REF, root)
            calibrated = Path(d) / 'calibrated'
            p50_corr.build(calibrated, root)
            compare_rebuild(p50_corr.ROOT, calibrated)
            if 'local90' in run.CASES:
                if 'd0src' in run.CASES and not (args.v1 or args.archive_inputs):
                    # Source only the six external originals from this installation.
                    v1 = Path(d)/'v1'
                    (v1/'routes').mkdir(parents=True)
                    for spec in extras.SPECS:
                        if spec['source']=='src':
                            rec = run.RECORDS[spec['alias']]
                            (v1/'routes'/(spec['projection']+'.npy')).write_bytes((P/'extensions'/rec['route_path']).read_bytes())
                    args.v1 = v1
                extensions = Path(d)/'extra'
                extras.build(extensions, args.v1, args.archive_inputs, root)
                compare_rebuild(P/'extensions', extensions)
                result['external_replays'] = 12 if 'd0src' in run.CASES else 0
        result['frozen_inputs_rebuilt']=True
    print(json.dumps(result,indent=2))
