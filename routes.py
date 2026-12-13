"""CPU projection and scheduling. Reuse V1 reconstruction verbatim. EP32 ON accounts for cross-node retained fragments."""
import numpy as np,hashlib
R,E,K,H,F,NODE=32,256,8,3584,1792,8
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()

def apportion(num,den,target):
    """Exact integer largest remainder on last axis; stable index tie break."""
    num=np.asarray(num,np.int64);den=np.asarray(den,np.int64)
    q,rem=np.divmod(num,den)
    extra=np.asarray(target)-q.sum(-1)
    assert np.all((extra>=0)&(extra<=q.shape[-1]))
    order=np.argsort(-rem,axis=-1,kind='stable')
    additions=np.zeros_like(q)
    np.put_along_axis(additions,order,(np.arange(q.shape[-1])<extra[...,None]).astype(np.int64),axis=-1)
    q+=additions
    assert np.all(q.sum(-1)==target)
    return q

def project(x,m):
    x=np.asarray(x,np.int64);v=x.reshape(*x.shape[:-1],32,4,3)
    n=np.stack((2*v[...,0]+v[...,1],v[...,1]+2*v[...,2]),axis=-1).reshape(*x.shape[:-1],32,8)*m
    den=3*4096
    rt=apportion(n.sum(-1),den,R*m*K)
    out=apportion(n,den,rt)
    assert np.max(np.abs(out.sum(-1)-x.reshape(*x.shape[:-1],32,12).sum(-1)*(m/6144)))<1.000001
    return out.reshape(*x.shape[:-1],E)

def slice_counts(x,m,start):
    s=np.asarray(x,np.int64)[...,start:start+E];den=s.sum(-1,keepdims=True)
    assert np.all(den>0)
    return apportion(s*(R*m*K),den,R*m*K)

def distribute(v,m):
    """Synthetic per-source near-uniform count, exact row and column margins."""
    c=np.repeat((v//R)[None,:],R,axis=0);offset=0
    for e,k in enumerate(v%R):
        c[(np.arange(k)+offset)%R,e]+=1;offset=(offset+int(k))%R
    assert np.array_equal(c.sum(0),v) and np.all(c.sum(1)==m*K) and c.max()<=m
    return c

def reconstruct(c,rng,rounds=32):
    m=int(c.sum())//K;assert c.shape==(E,) and c.sum()==m*K and c.min()>=0 and c.max()<=m
    es=rng.permutation(E);a=np.repeat(es,c[es]).reshape(K,m).T.copy().astype(np.int32)
    for _ in range(rounds):
        u,v=rng.permutation(m)[:m//2*2].reshape(-1,2).T
        x=rng.integers(K,size=len(u));y=rng.integers(K,size=len(u));p=a[u,x].copy();q=a[v,y].copy()
        ok=(p!=q)&~(a[u]==q[:,None]).any(1)&~(a[v]==p[:,None]).any(1)
        a[u[ok],x[ok]]=q[ok];a[v[ok],y[ok]]=p[ok]
    a=a[rng.permutation(m)]
    a=np.take_along_axis(a,np.argsort(rng.random(a.shape),axis=1),axis=1)
    assert np.array_equal(np.bincount(a.ravel(),minlength=E),c) and np.all(np.diff(np.sort(a,axis=1),axis=1)>0)
    return a

def count_routes(a,m):
    assert a.shape==(R,m,K) and a.dtype==np.int32 and a.min()>=0 and a.max()<E
    assert np.all(np.diff(np.sort(a,axis=-1),axis=-1)>0)
    c=np.stack([np.bincount(t.ravel(),minlength=E) for t in a]);assert np.all(c.sum(1)==m*K) and c.max()<=m
    return c

def moon(v,m):
    """CPU replica of current MoonEP placement, not device output.
    moonep_rank.cpp 1212-1238, 1312-1358 (6cbf520). Ties by lowest ID.
    Allocation [expert, execution rank]; physical slot order not modeled.
    """
    avg=m*K;home=np.arange(E)//8;loads=v.reshape(R,8).sum(1);cap=((int(loads.max())+255)//256)*256
    alloc=np.zeros((E,R),np.int64);alloc[np.arange(E),home]=v
    if int(loads.max())*100>avg*115:
        bal=loads.copy()-avg;z=np.zeros((R,R),np.int64)
        for _ in range(R*R):
            o=int(bal.argmax());d=int(bal.argmin())
            if bal[o]<=0 or bal[d]>=0:break
            take=-int(bal[d]);z[o,d]=take;bal[o]-=take;bal[d]=0
        assert np.all(bal==0)
        for o in range(R):
            left=min(256,cap-avg);quota=z[o].copy();remain=alloc[o*8:(o+1)*8,o].copy()
            for _ in range(R+8):
                d=int(quota.argmax());j=int(remain.argmax())
                if quota[d]<=0 or remain[j]<=0:break
                take=min(int(quota[d]),int(remain[j]));e=o*8+j
                if o//8!=d//8 and 0<take<=left:
                    left-=take
                else:
                    alloc[e,d]+=take;alloc[e,o]-=take
                quota[d]-=take;remain[j]-=take
            assert not quota.any(),('quota left',o,quota)
        assert alloc.sum(0).max()<=avg+256
    assert np.array_equal(alloc.sum(1),v) and alloc.min()>=0
    guest=alloc.copy();guest[np.arange(E),home]=0
    copies=guest>0;off=loads;on=alloc.sum(0);home_rows=alloc[np.arange(E),home].reshape(R,8).sum(1)
    outgoing=copies.reshape(R,8,R).sum((1,2));incoming=copies.sum(0)
    assert incoming.max()<=8 and on.max()<=cap
    cross=(home[:,None]//NODE!=np.arange(R)[None,:]//NODE)&copies
    stats=dict(plan_peak=int(on.max()),plan_min=int(on.min()),replicas=int(copies.sum()),cross_replicas=int(cross.sum()),max_owner_copies=int(outgoing.max()),max_helper_copies=int(incoming.max()),dual_ranks=int(((incoming>0)&(outgoing>0)).sum()),small_replicas=int(((guest>0)&(guest<256)).sum()),min_home_rows=int(home_rows.min()),moved_rows=int(guest.sum()),moved_fraction=float(guest.sum()/v.sum()),max_physical_expert_rows=int(alloc.max()),tile_padding_rows=int((((alloc+255)//256)*256-alloc).sum()),off_large_experts=int((v>32768).sum()),on_large_slots=int((alloc>32768).sum()))
    return alloc,stats

def traffic(c,alloc):
    """Device proportional quotas: ascending destinations, stable source ties."""
    mat=np.zeros((R,R),np.int64)
    for e in range(E):
        remaining=c[:,e].copy();total=int(remaining.sum())
        for d in np.flatnonzero(alloc[e]):
            demand=int(alloc[e,d]);assert total>=demand>0
            if demand==total:take=remaining.copy()
            else:
                take,res=np.divmod(remaining*demand,total);extra=demand-int(take.sum());take[np.argsort(-res,kind='stable')[:extra]]+=1
            mat[:,d]+=take;remaining-=take;total-=demand
        assert total==0 and not remaining.any()
    assert np.array_equal(mat.sum(0),alloc.sum(0)) and np.array_equal(mat.sum(1),c.sum(1))
    return mat

def matrix_stats(t):
    b=t.reshape(4,8,4,8).sum((1,3));rem=t.copy();np.fill_diagonal(rem,0)
    return dict(max_peer_rows=int(t.max()),max_remote_peer_rows=int(rem.max()),cross_node_fraction=float((b.sum()-np.trace(b))/b.sum()),max_cross_node_ingress_rows=int((b.sum(0)-np.diag(b)).max()))

def load_stats(v,m):
    l=v.reshape(R,8).sum(1);avg=m*K;b=l.reshape(4,8).sum(1)
    return dict(rank_peak_rows=int(l.max()),rank_min_rows=int(l.min()),rank_peak_ratio=float(l.max()/avg),maxvio=float(l.max()/avg-1),rank_cv=float(l.std()/avg),expert_peak_ratio=float(v.max()/m),max_expert_rows=int(v.max()),zero_experts=int((v==0).sum()),hot_ranks=int((l*100>avg*115).sum()),blade_peak_ratio=float(b.max()/(8*avg)),min_moved_rows=int(np.maximum(l-avg,0).sum()),native_capacity=int((l.max()+255)//256*256))

def synth(v,m,peak):
    avg=m*K;high=int(v.reshape(R,8).sum(1).max());den=high-avg;a=peak-avg
    assert 0<=a<=den
    num=v.reshape(R,8)*a+m*(den-a)
    rank=apportion(num.sum(1),den,R*avg)
    out=apportion(num,den,rank).ravel()
    assert out.reshape(R,8).sum(1).max()==peak
    return out

def cluster(a,seed):
    """Artificial communication-locality stress. Permute full token rows only."""
    rng=np.random.default_rng(seed);m=a.shape[1];rows=a.reshape(-1,K)[rng.permutation(R*m)]
    groups=rng.permutation(R);key=groups[rows[:,0]//8]
    result=rows[np.argsort(key,kind='stable')].reshape(R,m,K)[rng.permutation(R)]
    assert np.array_equal(np.bincount(result.ravel(),minlength=E),np.bincount(a.ravel(),minlength=E))
    return np.ascontiguousarray(result)
