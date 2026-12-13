"""EP32 200B. One foreground run only, e.g. python run.py p50corr-on."""
from build import HERE,REPO,ROOT,BASE,IMAGE,USER,GROUP,IFACE,lab,git,run,ssh,build
import argparse,subprocess as sp,concurrent.futures as cf,time,sys,shlex,hashlib,tarfile,io,json,secrets,csv,datetime
import numpy as np
import host
import re
import quality

if not __debug__: raise RuntimeError('Run with assertions enabled')
REF=HERE/'reference'
if not (REF/'manifest.csv').is_file():raise SystemExit('Generate inputs locally with python -B generate.py')
RECORDS, ROOTS = {}, {}
for folder in (REF, HERE/'calibrated', HERE/'extensions', HERE/'traces'):
    if not (folder/'manifest.csv').is_file():
        continue
    with (folder/'manifest.csv').open(encoding='utf-8-sig') as stream:
        for entry in csv.DictReader(stream):
            alias, name = entry['alias'], entry['case']
            if (alias in RECORDS or not re.fullmatch('[a-z0-9_]+', alias)
                    or not re.fullmatch('[a-zA-Z0-9_]+', name)
                    or entry['route_path'] != f'routes/{name}.npy'
                    or entry['meta_path'] != f'meta/{name}.npz'):
                raise ValueError('Invalid or repeated case ' + alias)
            RECORDS[alias] = entry
            ROOTS[alias] = folder
CASES={k:v['case'] for k,v in RECORDS.items()}
if len(set(CASES.values())) != len(CASES):
    raise ValueError('Duplicate case name')
CORE = [alias for alias in RECORDS if ROOTS[alias] == REF]
DAILY_CASES = ('dev_p50_corr', 'dev_p50', 'dev_p90')
DAILY_CAPACITY = 78080


def resolve_capacity(rec, requested=None):
    minimum = int(rec['native_capacity'])
    if requested is None:
        requested = DAILY_CAPACITY if rec['case'] in DAILY_CASES else minimum
    if requested < minimum or requested % 256:
        raise ValueError(f'Capacity must be a multiple of 256 and at least {minimum}')
    return requested


def check_inputs(alias):
    ref = ROOTS[alias]
    files = [row.split() for row in (ref/'inputs.sha256').read_text().splitlines()]
    required = {'frames.csv', 'manifest.csv'}
    if ref == HERE/'traces':
        required.add('mapping.csv')
    if len(files) != len(required) or {f for h, f in files} != required:
        raise ValueError('Unexpected input checksum index')
    for h, f in files:
        if digest((ref/f).read_bytes())!=h: raise ValueError(f+' changed')
    rec=RECORDS[alias]
    if ref == REF:
        from generate import tags
        expected = tags[rec['case']]['sha']
    elif ref == HERE/'calibrated':
        import p50_corr
        if alias != p50_corr.ALIAS or rec['case'] != p50_corr.NAME:
            raise ValueError('Unknown calibrated replay')
        expected = p50_corr.SHA
    elif ref == HERE/'extensions':
        from extras import SPECS
        expected = next(s['sha'] for s in SPECS if s['alias']==alias)
    else:
        expected = rec['route_sha256']
    if expected != rec['route_sha256']:
        raise ValueError('Route differs from frozen recipe')
    for what in ['route','meta']:
        if digest((ref/rec[what+'_path']).read_bytes())!=rec[what+'_sha256']:raise ValueError(what+' changed')
    return rec
MODES=('native','fixed','on')
OPTIONS=[c+'-'+m for c in CASES for m in MODES]
q=shlex.quote
def parallel(nodes,fn):
    with cf.ThreadPoolExecutor(max_workers=len(nodes)) as pool:
        jobs={n:pool.submit(fn,n) for n in nodes}
        return {n:j.result() for n,j in jobs.items()}
def remote(n,a=None):
    src=(HERE/'host.py').read_text()
    if a:a=dict(a,iface=IFACE,data_host=lab['data_host'],share_gid=GROUP)
    return ssh(n)+['python3 -c '+q(src)+(' '+q(json.dumps(dict(a,node=n))) if a else '')]
def status(n):
    try:
        r=json.loads(sp.check_output(remote(n),stderr=sp.PIPE,timeout=28))
        print(f"{n:02}  OK={len(r['ok'])} process_free={len(r['idle'])} busy={len(r['pids'])} driver_reserved={len(r['reserved'])} eligible={host.free(r)}",flush=True)
        return r
    except Exception as e:
        print(n,'unavailable',type(e).__name__,flush=True)
        return None
def archive(files):
    b=io.BytesIO()
    with tarfile.open(fileobj=b,mode='w:gz') as tar:
        for name,data in files.items():
            f=tarfile.TarInfo(name); f.size=len(data);f.mode=0o664
            tar.addfile(f,io.BytesIO(data))
    return b.getvalue()
def digest(b):return hashlib.sha256(b).hexdigest()
def prepare(a,states,out):
    ep=len(a['nodes'])*8
    assert ep==32
    alias = next(k for k, name in CASES.items() if name == a['case'])
    ref, rec = ROOTS[alias], check_inputs(alias)
    if 'trial' not in a:
        a['trial'] = dict(block_id=None, order=[], reverse_pair=False, dw_rtol=quality.DEFAULT_DW_RTOL)
    a['trial']['started_ns'] = time.time_ns()
    a['cap']=resolve_capacity(rec, a.get('capacity'))
    a.update(frames=int(rec['frames']),route_sha256=rec['route_sha256'],meta_sha256=rec['meta_sha256'])
    driver='experiments/megamoe/tests/w8a8/run_flexbal_training.py'
    driver_bytes=sp.check_output(['git','show',a['commit']+':'+driver],cwd=REPO)
    protocol_files = ('worker.py','launch.sh','gate.txt','driver_adapter.py','run.py','host.py','build.py','quality.py')
    files = {p: (HERE/p).read_bytes() for p in protocol_files}
    files['launch.sh']=files['launch.sh'].replace(b'__DATA_IFACE__',IFACE.encode())
    if a.get('timer'):
        files['timer.enabled']=b'1\n'
    meta=rec['meta_path'];route=rec['route_path']
    assert int(rec['ep'])==ep and int(rec['num_experts'])==ep*8
    a.update(ep=ep,experts=8*ep)
    files[route]=(ref/route).read_bytes()
    assert digest(files[route])==rec['route_sha256']
    assert digest((ref/meta).read_bytes())==rec['meta_sha256']
    files[meta]=(ref/meta).read_bytes()
    for n in a['nodes']:
        s=states[n]
        files['group'+str(n)]=f"root:x:0:\nHwHiAiUser:x:1000:{USER}\n{USER}:x:{s['gid']}:\nshare:x:{GROUP}:{USER}\n".encode()
        files['passwd'+str(n)]=f"root:x:0:0:root:/root:/bin/bash\n{USER}:x:{s['uid']}:{s['gid']}:runner:/tmp:/bin/bash\n".encode()
    a['protocol']=digest(b''.join(files[p] for p in protocol_files))
    if a.get('timer'):
        ref_job = json.loads((HERE/'results'/a['reference']/'job.json').read_bytes())
        if ref_job['protocol'] != a['protocol']:
            raise ValueError('Timer requires matching performance protocol')
    lock=dict(commit=a['commit'],trial=a['trial'],protocol=a['protocol'],mode=a['mode'],files={driver:digest(driver_bytes)},route=route,meta=meta,capacity=a['cap'],
              candidate=dict(source_tree=git('rev-parse',a['commit']+'^{tree}'),nodes=a['nodes'],route_sha256=rec['route_sha256'],image=IMAGE),
              inputs={route:rec['route_sha256'],**{p:digest(v) for p,v in files.items()}})
    files['source_lock.json']=json.dumps(lock,indent=2).encode()
    files['job.json']=json.dumps(a,indent=2).encode()
    for p in ('source_lock.json','job.json'):(out/p).write_bytes(files[p])
    run(1,f"""set -e;umask 0002; mkdir -p {ROOT}/jobs; mkdir {a['folder']}; cd {a['folder']}
mkdir out routes; tar xzf -
echo '{rec["route_sha256"]}  {route}' | sha256sum -c -
""",input=archive(files))
def probe(n,a,out):
    with (out/f'probe-{n}.log').open('wb') as f:
        r=sp.run(remote(n,dict(a,task='probe')),stdout=f,stderr=sp.STDOUT,timeout=135)
    if r.returncode or 'NATIVE_LOAD_OK' not in (out/f'probe-{n}.log').read_text(errors='replace'):
        raise RuntimeError(f'node {n} CPU probe failed, see {out}')
    print(n,'CPU probe passed',flush=True)
def supervise(a,out):
    nodes=a['nodes']
    jobs={}; logs={}
    def send(p,msg):
        p.stdin.write((msg+'\n').encode());p.stdin.flush()
    try:
        for n in nodes:
            logs[n]=(out/f'node-{n}.log').open('wb')
            jobs[n]=sp.Popen(remote(n,dict(a,task='run')),stdin=sp.PIPE,stdout=logs[n],stderr=sp.STDOUT)
        start=time.monotonic()
        while True:
            if any(p.poll()!=None for p in jobs.values()) or time.monotonic()-start>43:raise RuntimeError('four-way release blocked')
            if all(b'READY' in (out/f'node-{n}.log').read_bytes().splitlines() for n in nodes):break
            time.sleep(.3)
        print(datetime.datetime.now(),nodes,'ready, starting one short run',flush=True)
        for p in jobs.values():send(p,'go')
        start=last=time.monotonic()
        while True:
            live={n:p for n,p in jobs.items() if p.poll() is None}
            failed=[n for n,p in jobs.items() if p.returncode]
            if failed:raise RuntimeError(f'node failure or yield {failed}')
            if not live:break
            if time.monotonic()-start>635:raise TimeoutError('EP'+str(a['ep']))
            if time.monotonic()-last>30:
                last=time.monotonic()
                lines=(out/f'node-{nodes[0]}.log').read_text(errors='replace').splitlines()
                print('elapsed',round(last-start),'s, active hosts',list(live),'master:',(lines or [''])[-1][:160],flush=True)
            for p in live.values():
                try:send(p,'pulse')
                except BrokenPipeError:
                    if p.wait(timeout=8)!=0:raise
            time.sleep(4)
    finally:
        for p in jobs.values():
            try:p.stdin.close()
            except OSError:pass
        for f in logs.values():f.close()
        def close(n):
            p=jobs[n]
            try:p.wait(timeout=18)
            except sp.TimeoutExpired:pass
            if p.returncode!=0:
                sp.run(remote(n,dict(a,task='stop')),timeout=32,check=True)
            return status(n)
        if jobs:(out/'released.json').write_text(json.dumps(parallel(list(jobs),close)))
def expected_config(a):
    return dict(seq=4096,hidden=3584,ffn=1792,expert_per_rank=8,topk=8,timer=False,warmup=5,loops=30,
                        weight_grad_dtype='bf16',routed_master_dtype='bf16',shared_expert='fused',weight_quant='2d',
                        topk_weight_dtype='bf16',flexbal=a['mode']!='native',flexbal_fixed_owner=a['mode']=='fixed',
                        max_recv_tokens=a['cap'],shared_backward='fused',save_gmm1_output='mxfp8',save_dispatched_x=False,
                        shared_precision='mxfp8',shared_activation='swiglu',swiglu_limit=0,routed_scaling_factor=1,
                        flexbal_proportional=a['mode']!='native',compare_fixed_dw=a['mode']!='native',
                        seed=20260825,topk_weight_values='bf16-rounded',kernel_benchmark=None,skip=None,
                        flexbal_cost_ns=None,weight_grad_out=True,dispatch_bf16=False,save_shared_gate_up=True,
                        forward_dispatch='udma',forward_combine='udma',backward_redispatch='udma',backward_dispatch='udma',backward_combine='udma',
                        data_profile='random',microbatches=0,framework_rebuild=False,
                        routes='/runbench/routes/'+a['case']+'.npy')


def summarize(report,a):
    r=json.loads(report)
    ep=len(a['nodes'])*8
    if ep != 32 or not r['passed'] or r['ep']!=ep or r['source_provenance']['commit']!=a['commit']:raise ValueError('invalid provenance or precision')
    if 'route_sha256' in a:
        for tag in ('nodes','image','route_sha256'):
            assert r['source_provenance'][tag]==a[tag]
    c=r['config']
    for key,val in expected_config(a).items():
        if c[key]!=val:raise ValueError((key,c[key],val))
    # Older reference drivers predate these switches.
    if c.get('flexbal_planner', 'device') != 'device' or c.get('flexbal_locality_quota', False) is not False:
        raise ValueError('Expected device planner with proportional quotas')
    ranks=r['ranks']
    assert [x['rank'] for x in ranks]==list(range(ep))
    key=f'ep{ep}_accuracy_before_warmup'
    assert all(x['kernel_alignment']=='native_launch_after_rank_barrier' and
               x['udma_stages']==31 and x[key]['numerical_pass'] and
               x['weight_grad_dtypes']==dict.fromkeys(('dw1','dw2','shared_dw1','shared_dw2'),'torch.bfloat16') and
               len(x['bitwise_equal'])==8 and all(x['bitwise_equal'].values()) for x in ranks)
    result={'commit':a['commit'],'nodes':a['nodes'],'ep':ep,'experts':ep*8,'case':a['case'],'mode':a['mode'],'checks':ep*8,'peak_tflops':864}
    nf=a.get('frames',1)
    if 'protocol' in a:
        assert all(x[key]['validated_frames']==nf and x['replay_indices']==[j%nf for j in range(30)]
                   and x['kernel_replay_indices']==x['replay_indices'] for x in ranks)
    result.update(frames=nf,checks=ep*8*nf,capacity=a['cap'],route_sha256=a.get('route_sha256'),protocol=a.get('protocol'),
                  max_unsplit_dw_relative_l2=ranks[0][key].get('unsplit_dw_max_relative_l2'))
    if 'trial' in a:
        trial = a['trial']
        assert r['trial'] == trial and r['protocol'] == a['protocol']
        assert c['fuse_shared_and_redispatch'] is True
        errors = []
        for rank in ranks:
            checks = rank.get('microbatch_checks', [rank])
            assert len(checks) == nf
            for frame in checks:
                errors.extend(quality.validate_numeric(frame, rank['rank'], a['mode'], trial['dw_rtol']))
            if trial['reverse_pair']:
                assert nf == 5
                quality.validate_reverse(rank, a['mode'], trial['dw_rtol'])
        assert max(errors, default=None) == result['max_unsplit_dw_relative_l2']
        result.update(dw_rtol=trial['dw_rtol'], unsplit_dw_count=len(errors),
                      dw_p99_relative_l2=float(np.percentile(errors, 99)) if errors else None,
                      reverse_pair_checked=trial['reverse_pair'], block_id=trial['block_id'])
    if 'protocol' in a:
        assert len(r['wheel_sha256'])==64
        result['wheel_sha256']=r['wheel_sha256']
    result['max_window_mib']=max(x['symmetric_window_bytes'] for x in ranks)/2**20
    if a['mode']!='native':
        assert all(x[key]['device_plan_matches_cpu'] for x in ranks)
        allchecks=[z.get('microbatch_checks',[z]) for z in ranks]
        result['max_received']=max(max(z['flexbal_receive_counts']) for z in allchecks[0])
        result['identity_ranks_per_frame']=[sum(bool(t[j]['identity_execution']) for t in allchecks) for j in range(nf)]
    for name in ('kernel_ms','event_ms'):
        result[name]={}
        for i,label in enumerate(('forward','backward','complete')):
            x=np.array([z[name][label] for z in ranks])
            assert x.shape==(ep,30) and np.isfinite(x).all() and (x>0).all()
            if i==0: f=x
            if i==1: b=x
            if i==2 and name=='kernel_ms':np.testing.assert_allclose(x,f+b)
            times=x.max(0)
            med,p95=np.percentile(times,[50,95])
            result[name][label]=dict(p50_ms=float(med),p95_ms=float(p95),mfu_pct=float(100*1.644167168*(i+1)/med),
                mean_ms=float(times.mean()),aggregate_mfu_pct=float(100*1.644167168*(i+1)/times.mean()),
                per_frame_ms=[float(np.median(times[j::nf])) for j in range(nf)],slowest_rank=np.argmax(x,axis=0).tolist())
    return result
def collect(a,out,ok):
    files={f.name:f.read_bytes() for f in out.glob('*.log')}
    if (out/'released.json').exists():files['released.json']=(out/'released.json').read_bytes()
    folder=a['folder']+'/out'
    run(1,f'cd {folder} && tar xzf -',input=archive(files))
    for name in ('checks.json','report.json','runtime.json'):
        data=sp.run(ssh(1)+[f'cat {folder}/{name}'],stdout=sp.PIPE,stderr=sp.PIPE,timeout=55)
        if data.returncode==0:(out/name).write_bytes(data.stdout)
    if ok:
        if a.get('timer'):
            result=validate_timer(out,a)
        else:
            result=summarize((out/'report.json').read_bytes(),a)
        raw=json.dumps(result,indent=2)
        (out/'summary.json').write_text(raw)
        run(1,f'cat > {folder}/summary.json',input=raw.encode())
        print(raw)
def validate_timer(out,a):
    base=HERE/'results'/a['reference']
    ref=json.loads((base/'report.json').read_bytes())
    r=json.loads((out/'report.json').read_bytes())
    c=r['config']
    assert r['passed'] and r['ep']==32 and c['timer'] and c['kernel_benchmark']=='device'
    assert r['source_provenance']==ref['source_provenance']
    assert r['trial'] == a['trial'] and r['protocol'] == ref['protocol'] == a['protocol']
    for k,v in ref['config'].items():
        if k not in ('timer','kernel_benchmark','warmup','loops'):assert c[k]==v,(k,c[k],v)
    for i,(x,y) in enumerate(zip(ref['ranks'],r['ranks'],strict=True)):
        assert y['rank']==i and y['entry_exact'] and y['timer_exact'] and y['udma_stages']==31
        assert x['output_sha256']==y['output_sha256'] and len(y['output_sha256'])==8,(i,'hash')
        assert x['plan_digest']==y['plan_digest'] and y['ep32_accuracy_before_warmup']['device_plan_matches_cpu']
    assert len(r['ranks'])==32
    folder=a['folder']+'/out'
    run(1,f'cd {folder} && set -e; for n in $(seq 0 31); do test -s rank_${{n}}_profiler.json; for p in forward backward; do test -s timer/rank_${{n}}_${{p}}_time.bin; done;done')
    return dict(timer=True,reference=a['reference'],ranks=32,checks=256,exact=True,commit=a['commit'])
def trial_options(block_id, order, mode, dw_rtol, reverse_pair, frames, diagnostic=False):
    modes = order.split(',') if order else []
    if block_id is not None or order is not None:
        if (diagnostic or not block_id or not re.fullmatch('[A-Za-z0-9_.-]{1,80}', block_id)
                or len(modes) not in (2, 3) or len(set(modes)) != len(modes)
                or not set(modes) <= set(MODES) or mode not in modes):
            raise ValueError('Supply --block-id and --order with two or three distinct modes, Timer OFF')
    if reverse_pair and (frames != 5 or diagnostic):
        raise ValueError('--reverse-pair requires a five-frame performance job')
    if not 0 < dw_rtol <= 1:
        raise ValueError('--dw-rtol must be in (0, 1]')
    return dict(block_id=block_id, order=modes, dw_rtol=dw_rtol, reverse_pair=reverse_pair)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('case',choices=OPTIONS+['status','build','list'])
    ap.add_argument('--capacity',type=int,help='P50/P90 default 78080, other cases default to native bound')
    ap.add_argument('--nodes',default='1256',help='four distinct hosts, preserve rank order')
    ap.add_argument('--probe',action='store_true',help='no devices')
    ap.add_argument('--timer',metavar='RESULT_DIR_NAME',help='capture Timer and compare to a passed EP32 ON run')
    ap.add_argument('--block-id', help='Unique ID shared by a complete set of jobs')
    ap.add_argument('--order', help='Predeclared mode order, e.g. native,fixed,on')
    ap.add_argument('--dw-rtol', type=float, default=quality.DEFAULT_DW_RTOL)
    ap.add_argument('--reverse-pair', action='store_true', help='Also validate F1 F2 B2 B1 before warmup')
    if len(sys.argv) > 1 and sys.argv[1].startswith('p50corr-') and 'p50corr' not in CASES:
        ap.error('Generate the calibrated input once with python -B p50_corr.py')
    args=ap.parse_args()
    if args.case=='status':
        parallel([1,2,3,5,6,7,8],status);return
    if args.case=='list':
        for alias in CASES:
            v=check_inputs(alias)
            print(alias,v['case'],'frames',v['frames'],'default_cap',resolve_capacity(v),'minimum',v['native_capacity'])
        return
    if not (REPO/'.git').exists():ap.error('Supply a compatible DeepEP checkout at repo/')
    if args.case=='build':
        build();return
    nodes=list(map(int,args.nodes))
    if len(nodes)!=4 or len(set(nodes))!=4 or not set(nodes)<=set([1,2,3,5,6,7,8]):ap.error('need four distinct eligible hosts')
    rec=check_inputs(args.case.split('-')[0])
    try:
        args.capacity = resolve_capacity(rec, args.capacity)
        trial = trial_options(args.block_id, args.order, args.case.split('-')[1],
                              args.dw_rtol, args.reverse_pair, int(rec['frames']), args.timer or args.probe)
    except ValueError as error:
        ap.error(str(error))
    if args.timer and int(rec['frames'])!=1:ap.error('Timer is for static routes only')
    if args.timer:
        if not args.case.endswith('-on') or '/' in args.timer or '\\' in args.timer:ap.error('expected a local EP32 ON reference name')
        ref=HERE/'results'/args.timer
        a0=json.loads((ref/'job.json').read_bytes())
        assert a0['ep']==32 and not a0.get('timer') and a0['mode']=='on' and a0['case']==CASES[args.case.split('-')[0]]
        assert (ref/'summary.json').exists() and (ref/'report.json').exists()
        assert a0['nodes']==nodes and not a0['probe_only'] and a0['cap']==args.capacity
        assert a0['route_sha256']==rec['route_sha256'] and a0['meta_sha256']==rec['meta_sha256']
        assert a0['trial']['dw_rtol'] == trial['dw_rtol']
        summarize((ref/'report.json').read_bytes(),a0)
    dst=build(kind='timer' if args.timer else 'perf')
    if args.timer:assert dst.endswith('/'+a0['commit']+'-timer')
    states=parallel(nodes,status)
    if not nodes or any(not states[n] or (not args.probe and not host.free(states[n])) for n in nodes):
        print('No healthy idle set. No devices acquired.',flush=True)
        sys.exit(75)
    case,mode=args.case.split('-')
    token=secrets.token_hex(10)
    name=datetime.datetime.now().strftime('%Y%m%d-%H%M%S')+f'-ep{len(nodes)*8}-'+args.case+('-timer-' if args.timer else '-')+token
    out=HERE/'results'/name;out.mkdir(parents=True)
    a=dict(trial=trial,nodes=nodes,capacity=args.capacity,case=CASES[case],mode=mode,probe_only=args.probe,token=token,port=22000+secrets.randbelow(10000),
           commit=dst.split('/')[-1].split('-')[0],release=dst,folder=ROOT+'/jobs/'+name,image=IMAGE)
    if args.timer:a.update(timer=True,reference=args.timer)
    print('Output',out,a['folder'],flush=True)
    prepare(a,states,out)
    try:
        parallel(nodes,lambda n:probe(n,a,out))
    except Exception:
        collect(a,out,False)
        raise
    if args.probe:
        collect(a,out,False)
        print('CPU probe only. No devices acquired.')
        return
    ok=False
    try:
        supervise(a,out);ok=True
    finally:collect(a,out,ok)
if __name__=='__main__':main()
