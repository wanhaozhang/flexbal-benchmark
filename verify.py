"""Offline tests for the data, actual gate, packing, driver rotation and report reader. No SSH."""
from pathlib import Path
import csv, json, tempfile, textwrap, io, tarfile, copy, sys, argparse
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import build,driver_adapter as ad,run,routes as b,generate,analyze
P=run.HERE
assert __debug__
def rejects(f):
    try:f()
    except (ValueError,RuntimeError,AssertionError):return
    raise AssertionError('negative test accepted')
def gate_for(rec,mode):
    t=(P/'gate.txt').read_text()
    env={'args':SimpleNamespace(routes=run.REF/rec['route_path'],flexbal=mode!='native',flexbal_fixed_owner=mode=='fixed')}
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
          fixed_owner_dw={'dw1':[dict(relative_l2=0,nonfinite=0)]}))
    return records
def ordered(a):return np.sort(a.reshape(-1,8).copy().view('V32').ravel())
def dataset():
    rows=list(csv.DictReader((run.REF/'frames.csv').open(encoding='utf-8-sig')))
    assert len(rows)==34 and len(run.CASES)==22
    for alias in run.CASES:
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
def packing():
    for alias in ('p90','cluster90','shift'):
        with tempfile.TemporaryDirectory(dir=P) as folder,patch.object(run,'run') as upload:
            d=Path(folder);a=dict(case=run.CASES[alias],nodes=[1,2,5,6],mode='on',commit=build.git('rev-parse','HEAD'),folder='/dummy',probe_only=True)
            run.prepare(a,{i:dict(uid=1,gid=1) for i in a['nodes']},d)
            with tarfile.open(fileobj=io.BytesIO(upload.call_args.kwargs['input']),mode='r:gz') as tar:
                for member in tar:
                    dst=d/member.name;dst.parent.mkdir(exist_ok=True)
                    dst.write_bytes(tar.extractfile(member).read())
            lock=json.loads((d/'source_lock.json').read_bytes())
            assert all(b.sha(d/k)==h for k,h in lock['inputs'].items())
            with patch.object(ad,'ROOT',d):
                f,s=ad.adapted_source(run.REPO);compile(s,str(f),'exec')
                assert s.index('EP{world}_ACCURACY_PASS_BEFORE_WARMUP') < s.index('            for _ in range(args.warmup):')
                assert 'y, _ = forward(microbatch=frame)' in s and 'forward(with_counts, microbatch=next_frame())' in s
                assert 'output["wheel_sha256"]' in s
                seq=textwrap.dedent(s[s.index('        replay_log = []'):s.index('        def step(with_counts=False):')])
                env=dict(args=SimpleNamespace(warmup=5),local_routes=range(a['frames']))
                exec(seq,env)
                for _ in range(2):
                    assert [env['next_frame']() for j in range(35)][5:]==[j%a['frames'] for j in range(30)]
                    env['replay_log'].clear()
    return dict(pack_and_compile=3,driver_cycle_tests=6)
def archived(folder):
    p=Path(folder)
    a=json.loads((p/'job.json').read_bytes());assert a['case']=='dev_p90' and a['mode']=='on'
    raw=(p/'report.json').read_bytes();archive=json.loads(raw)
    gate=gate_for(run.RECORDS['p90'],'on');assert gate(archive['ranks'])['device_plan_matches_cpu']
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
    args=ap.parse_args()
    for f in P.glob('*.py'):compile(f.read_bytes(),str(f),'exec')
    result=dict(cpu_only=True,manifest=b.sha(run.REF/'manifest.csv'),**dataset())
    if (run.REPO/'.git').exists():
        result.update(operator=build.git('rev-parse','HEAD'),**packing())
    else: result['operator_adapter']='skipped: supply DeepEP checkout in repo/'
    if args.archive:result.update(archived(args.archive))
    if args.rebuild:
        with tempfile.TemporaryDirectory(dir=P) as d:
            root=Path(d)/'check';generate.build(root)
            for f in run.REF.rglob('*'):
                if f.is_file():assert b.sha(f)==b.sha(root/f.relative_to(run.REF)),f
        result['all_inputs_regenerated']=True
    print(json.dumps(result,indent=2))
