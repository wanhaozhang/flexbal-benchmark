"""Extract the small replay source from the local raw capture. Read-only with respect to V1."""
import csv, json, sys, hashlib
from pathlib import Path
import numpy as np
from routes import project, sha
p=Path(__file__).resolve().parent
base=p.parent
dev=base/'Pangu200B_EP32_Benchmark'
rows={r['case']:r for r in csv.DictReader((dev/'manifest.csv').open(encoding='utf-8-sig'))}
keys=[]; raw=[]; files={}
for f in sorted((base/'ep_load-512-261211-pangu').rglob('*.jsonl')):
    files[f.name]=sha(f)
    for line in f.read_text(encoding='utf8').splitlines():
        j=json.loads(line);m=j['metrics']
        for l,b,v in zip(m['global_layer_id'],m['microbatch_id'],m['tokens_per_expert'],strict=True):
            assert b==0
            keys.append((j['rank'],j['iteration'],l));raw.append(v)
x=np.array(raw)
assert len(files)==8 and len(set(keys))==15200 and x.shape==(15200,384) and x.min()>=0 and np.all(x.sum(1)==1572864)
z=project(x,4096);r=z.reshape(-1,32,8).sum(2).max(1)/32768
e=z.max(1)/4096
summary={'files':files,'n':len(x),'numpy':np.__version__,'rank_q50_q90_q99':np.quantile(r,[.5,.9,.99]).tolist(),
'raw_expert_q50_q90':np.quantile(x.max(1)/4096,[.5,.9]).tolist(),'proj_expert_q50_q90':np.quantile(e,[.5,.9]).tolist()}
entries={}
for name in ['control_balanced','dev_p50','dev_p90','source_cluster_p50','source_cluster_p90','dev_p99','holdout_p50','holdout_p90','control_threshold_below','control_threshold_above','control_light130']:
    row=rows[name]; k=tuple(int(row[t]) for t in ('record_rank','iteration','layer'))
    route=dev/row['route_path']
    assert sha(route)==row['route_sha256']
    entries[name]=dict(key=k,seed=int(row['seed']),sha=sha(route))
    a=np.load(route)
    if name in ('control_balanced','dev_p50','dev_p90'):
        ref=Path(sys.argv[1])/(name+'.npz') if len(sys.argv)>1 else None
        if ref is None:continue
        np.save(p/('anchor_'+name+'.npy'),np.load(ref)['allocation_cpu'])
extra=[(64,5,19),(128,32,19)]+[(192,t,6) for t in [*range(30,35),*range(90,95),0,20,40,60,80]]
selected=sorted(set([t['key'] for t in entries.values()]+extra))
data={','.join(map(str,k)):x[keys.index(k)].tolist() for k in selected}
pop=list(csv.DictReader((dev/'population.csv').open(encoding='utf-8-sig')))
order=[tuple(int(t[k]) for k in ('record_rank','iteration','layer')) for t in pop]
cluster_seed={k:20261211+500+order.index(entries['dev_'+k]['key']) for k in ('p50','p90')}
summary['windows']=[]
for start in range(0,100,10):
    sub=np.array([start<=i<start+10 for _,i,_ in keys])
    summary['windows'].append([start,*np.percentile(r[sub],[50,90]).tolist()])
(p/'capture.json').write_text(json.dumps(dict(summary=summary,cluster_seed=cluster_seed,seeds=entries,records=data),indent=1),encoding='utf8')
print('Archived',len(data),'vectors from',len(x),'observations')

# Independently verify the frozen projections when the external capture is available.
from generate import cases_spec,peak_variant
from routes import slice_counts,synth
for entry in cases_spec:
    for frame in entry['frames']:
        sample=x[keys.index(tuple(frame['key']))]
        rows=project(sample[None],4096)[0]
        if entry['projection']=='peak':rows=peak_variant(sample,rows)
        if entry['projection']=='slice0':rows=slice_counts(sample[None],4096,0)[0]
        if entry['projection']=='control':
            rows=synth(rows,4096,dict(balanced=32768,below=37683,above=37684,light=42598)[entry['alias']])
        assert np.array_equal(rows,frame['counts']),entry['alias']
print('Raw-to-projected verification passed')
