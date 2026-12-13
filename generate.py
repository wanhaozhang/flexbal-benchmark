"""Regenerate a V2 dataset from projected E256 counts in cases.json, without changing an existing dataset."""
from pathlib import Path
import numpy as np, csv, json, argparse
import routes as b
P=Path(__file__).resolve().parent
cases_spec=json.loads((P/'cases.json').read_text(encoding='utf8'))
tags={t['name']:t for t in cases_spec}
def peak_variant(x,v):
    # Keep the hottest expert per virtual rank as large as the new rank budget permits.
    # Allocate remaining rows among 7 bins by exact largest remainder, in original ID order.
    y=[]
    for group,budget in zip(x.reshape(32,12),v.reshape(32,8).sum(1)):
        j=int(group.argmax())
        rest=np.delete(group,j)
        # Stress design: reserve >=20% of the raw non-peak mass to avoid artificial zero bins.
        top=min(int(group[j]),int(budget)-(int(rest.sum())+4)//5)
        weights=np.array([g.sum() for g in np.array_split(rest,7)])
        tail=b.apportion(weights*(budget-top),max(1,int(weights.sum())),budget-top)
        y.append(np.insert(tail,j*8//12,top))
    return np.array(y).ravel()
def make(v,seed):
    rng=np.random.default_rng(seed)
    return np.stack([b.reconstruct(c,rng) for c in b.distribute(v,4096)])
def shuffle(a,seed):
    return np.random.default_rng(seed).permutation(a.reshape(-1,8)).reshape(a.shape)
def write(path,rows):
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
def writer(root):
    assert __debug__
    root.mkdir(parents=True,exist_ok=False)
    for sub in ['meta','routes']:(root/sub).mkdir()
    cases=[];frames=[]
    def add(alias,name,kind,src,keys,arrs,seeds):
        arrs=np.stack(arrs);n=len(keys); assert len(arrs)==n==len(seeds)
        route='routes/'+name+'.npy';meta='meta/'+name+'.npz'
        np.save(root/route,arrs if n>1 else arrs[0])
        if name in tags: assert b.sha(root/route)==tags[name]['sha'],name
        arrays=[];cap=0
        for frame,(key,ids,seed) in enumerate(zip(keys,arrs,seeds)):
            c=b.count_routes(ids,4096);v=c.sum(0);a,plan=b.moon(v,4096)
            if (P/('anchor_'+name+'.npy')).exists():
                assert np.array_equal(a,np.load(P/('anchor_'+name+'.npy')))
            l=b.load_stats(v,4096)
            cap=max(cap,l['native_capacity'])
            fixed=c.reshape(32,32,8).sum(2);on=b.traffic(c,a)
            remote=np.arange(32)[:,None]//8!=np.arange(32)[None,:]//8
            arrays.append(dict(global_counts=v,source_counts=c,allocation_cpu=a,peer_rows_off=fixed,peer_rows_on_cpu=on))
            frames.append(dict(alias=alias,frame=frame,record_rank=key[0],iteration=key[1],layer=key[2],seed=seed,projection=kind,source=src,
                               **l,**plan,src_max_span=int(np.ptp(c,axis=0).max()),off_cross_max=fixed[remote].max(),on_cross_max=on[remote].max(),
                               on_cross_fraction=on[remote].sum()/1048576))
        np.savez_compressed(root/meta,**{k:np.stack([u[k] for u in arrays]) if n>1 else arrays[0][k] for k in arrays[0]})
        cases.append(dict(alias=alias,case=name,ep=32,num_experts=256,seq=4096,topk=8,frames=n,projection=kind,source=src,native_capacity=cap,route_path=route,meta_path=meta,route_sha256=b.sha(root/route),meta_sha256=b.sha(root/meta)))
        print(alias,name,n,cap,flush=True)
    def finish():
        write(root/'manifest.csv',cases);write(root/'frames.csv',frames)
        (root/'inputs.sha256').write_text(''.join(f'{b.sha(root/f)}  {f}\n' for f in ['manifest.csv','frames.csv']))
    return add, finish

def build(root):
    add,finish=writer(root)
    cache={}
    for case in cases_spec:
        name,alias,kind,src=(case[k] for k in ('name','alias','projection','source'))
        arrs=[];keys=[];seeds=[]
        for frame in case['frames']:
            key=frame['key'];seed=frame['seed'];v=np.array(frame['counts'],np.int64)
            assert v.shape==(256,) and v.sum()==1048576 and v.min()>=0
            if src=='uniform':
                ids=make(v,seed)
            elif len(case['frames'])>1:
                ids=shuffle(make(v,seed),seed+5000)
            else:
                parent=cache['p'+alias[-2:]]
                ids=shuffle(parent,seed) if src=='random' else b.cluster(parent,seed)
            assert np.array_equal(b.count_routes(ids,4096).sum(0),v)
            arrs.append(ids);keys.append(key);seeds.append(seed)
        if alias in ('p50','p90'):cache[alias]=arrs[0]
        add(alias,name,kind,src,keys,arrs,seeds)
    finish()
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,default=P/'reference')
    dest = ap.parse_args().out
    build(dest)
    if dest.resolve() == (P / 'reference').resolve():
        import p50_corr
        if not p50_corr.ROOT.exists():
            p50_corr.build()
