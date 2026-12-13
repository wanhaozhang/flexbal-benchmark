"""Re-read validated reports. Compare only options within a single environment and workload."""
import json, csv, argparse, statistics, collections
from pathlib import Path
import run
def read(path):return json.loads(path.read_bytes())
def load(root):
    for job in sorted(root.glob('*/job.json')):
        d=job.parent; a=read(job)
        if a.get('probe_only') or a.get('timer') or not (d/'summary.json').is_file():continue
        if not a.get('protocol'):raise ValueError('unknown protocol '+d.name)
        lock=read(d/'source_lock.json'); raw=(d/'report.json').read_bytes();report=json.loads(raw)
        s=run.summarize(raw,a)
        if s!=read(d/'summary.json') or report['source_provenance']!=dict(lock['candidate'],commit=lock['commit']):
            raise ValueError('inconsistent report '+d.name)
        assert lock['inputs'][lock['meta']]==a['meta_sha256'] and lock['capacity']==a['cap']
        key=(a['case'],a['commit'],''.join(map(str,a['nodes'])),a['cap'],a['route_sha256'],a['meta_sha256'],
             a['image'],a['protocol'],s['wheel_sha256'])
        yield key,a['mode'],d,s,report
def export(root):
    out=[]; groups=collections.defaultdict(lambda:collections.defaultdict(list)); comparisons=[];details=[];pairs=[]
    for k,mode,d,s,r in load(root):
        hashes={(j,t['rank'],param):val for t in r['ranks'] for j,frame in enumerate(t.get('microbatch_checks',[t])) for param,val in frame['output_sha256'].items()}
        assert len(hashes)==32*8*s['frames']
        groups[k][mode].append((s,d,hashes))
        for boundary in ('event_ms','kernel_ms'):
            for phase in ('forward','backward','complete'):
                v=s[boundary][phase]
                out.append(dict(job=d.name,case=k[0],mode=mode,commit=k[1],nodes=k[2],capacity=k[3],boundary=boundary,phase=phase,
                    max_unsplit_dw_relative_l2=s['max_unsplit_dw_relative_l2'],window_mib=s['max_window_mib'],**v))
        for rank in r['ranks']:
            for j,frame in enumerate(rank.get('microbatch_checks',[rank])):
                for name,experts in frame.get('fixed_owner_dw',{}).items():
                    for e in experts: details.append(dict(job=d.name,frame=j,rank=rank['rank'],param=name,**e))
    for k,m in groups.items():
        for src,dst in [('native','on'),('fixed','on'),('native','fixed')]:
            if not m[src] or not m[dst]:continue
            for (_,x,hx),(_,y,hy) in zip(m[src],m[dst]):
                for param in sorted({z[2] for z in hx}):
                    keys=[z for z in hx if z[2]==param]
                    pairs.append(dict(case=k[0],baseline=x.name,candidate=y.name,param=param,rank_frames=len(keys),
                        same_hash=sum(hx[z]==hy[z] for z in keys),different_hash=sum(hx[z]!=hy[z] for z in keys)))
            for b in ('event_ms','kernel_ms'):
                for phase in ('forward','backward','complete'):
                    def median(mode,metric):
                        return statistics.median(s[b][phase][metric] for s,d,_ in m[mode])
                    t0,t1=[median(z,'p50_ms') for z in (src,dst)]
                    comparisons.append(dict(case=k[0],commit=k[1],nodes=k[2],cap=k[3],protocol=k[7],wheel=k[8],route=k[4],reference=k[5],
                       baseline=src,candidate=dst,baseline_runs=len(m[src]),candidate_runs=len(m[dst]),boundary=b,phase=phase,
                       baseline_ms=t0,candidate_ms=t1,speedup=t0/t1,delta_latency_pct=(t1/t0-1)*100,
                       aggregate_speedup=median(src,'mean_ms')/median(dst,'mean_ms'),
                       baseline_jobs='|'.join(d.name for _,d,_ in m[src]),candidate_jobs='|'.join(d.name for _,d,_ in m[dst])))
                    if phase=='complete':print(k[0],k[1][:8],b,src,'->',dst,round(t0/t1,3),'x')
    for name,records in [('performance',out),('comparisons',comparisons),('dw_errors',details),('cross_mode_hashes',pairs)]:
        path=root/(name+'.csv')
        with path.open('w',encoding='utf-8-sig',newline='') as f:
            if records:
                w=csv.DictWriter(f,list(records[0]));w.writeheader();w.writerows(records)
        print(name,len(records))
    if not comparisons:print('No matched modes yet. Probe, failed and Timer jobs are excluded.')
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,default=run.HERE/'results')
    args=ap.parse_args();args.root.mkdir(exist_ok=True);export(args.root)
