"""P50corr EP32 single-frame replay. Python + NumPy, no network, device or repository.
Benchmark 30ce280 (routes.py, generate.py, p50_corr.py), DeepEP e2d0e38.
Copyright (c) 2026, Wanhao Zhang. Run python replay.py --help for options.
"""
import argparse, base64, csv, hashlib, io, json
from pathlib import Path
import numpy as np

R,E,K,M=32,256,8,4096
CAPACITY=78080
equal=np.testing.assert_array_equal
RAW=[10933, 2125, 1312, 6298, 5706, 724, 591, 15090, 4114, 4950, 2807, 2047, 3531, 1825, 5666, 2265, 2940, 9040, 4414, 399, 2015, 5802, 982, 2855, 878, 2042, 5386, 4254, 6617, 3151, 1439, 10476, 939, 1041, 6771, 1234, 1443, 7553, 902, 2069, 3607, 735, 760, 3418, 4915, 5952, 2884, 1086, 1382, 5973, 817, 6161, 1788, 894, 3034, 640, 5209, 5620, 1480, 6610, 2571, 3633, 2805, 381, 6877, 356, 942, 5131, 15294, 11621, 1940, 1087, 2133, 3814, 699, 2046, 552, 561, 9107, 852, 901, 732, 4384, 971, 4303, 17234, 1696, 2587, 1014, 3345, 3388, 8478, 1680, 1267, 1042, 3924, 7522, 487, 1017, 1243, 6635, 5374, 8849, 2526, 2348, 9110, 709, 2133, 3268, 720, 1803, 4536, 1550, 6381, 4489, 161, 15087, 456, 12216, 1498, 2541, 1371, 1149, 12911, 2644, 6056, 11714, 2117, 8345, 8277, 2910, 5872, 1672, 2613, 7458, 1494, 761, 1333, 1009, 1292, 1191, 2651, 7457, 5769, 954, 5244, 798, 5245, 3754, 6590, 667, 1289, 1682, 708, 6105, 222, 638, 2137, 3599, 7388, 5043, 1170, 3607, 4130, 16091, 18104, 5978, 3884, 7288, 6882, 3390, 1237, 1895, 446, 4694, 4694, 1920, 4588, 1312, 3678, 602, 1792, 735, 2827, 1585, 1697, 2907, 4073, 2608, 4098, 1532, 1264, 26229, 2250, 1092, 2395, 4936, 6851, 9302, 1362, 2545, 18206, 2720, 7725, 6982, 1347, 9932, 2659, 5681, 1264, 2569, 1181, 667, 7238, 6400, 621, 957, 407, 28983, 1344, 2013, 9542, 5508, 1246, 3231, 8694, 5255, 841, 11189, 11876, 5365, 10604, 9909, 2574, 3306, 5316, 6337, 3421, 9262, 1872, 6465, 453, 3150, 1685, 1564, 13363, 8925, 13032, 4447, 4452, 3278, 4827, 5643, 3855, 2136, 17686, 2719, 340, 5062, 3038, 544, 7547, 8839, 6333, 5914, 2543, 819, 11493, 6705, 10297, 547, 2954, 766, 2375, 3634, 3470, 2403, 474, 3091, 9648, 438, 1300, 523, 2398, 3586, 843, 707, 3229, 2747, 5073, 1271, 5113, 1903, 2040, 7360, 1026, 4701, 1586, 1924, 1635, 16705, 7275, 1480, 366, 5216, 3665, 729, 1278, 18937, 2477, 1992, 2239, 1734, 2810, 809, 7610, 12350, 535, 2063, 5428, 2308, 6528, 7229, 3033, 502, 3993, 4620, 2909, 8572, 1446, 3055, 4024, 1180, 9276, 854, 4353, 14443, 6056, 2152, 1481, 603, 1069, 1869, 290, 1495, 1689, 1569, 1956, 2449, 2920, 2328, 15448, 8608, 1991, 4905, 1273, 747, 968, 5932, 1127, 1373, 3418, 2833, 5493, 5476, 6013, 788, 2747, 1253, 5657, 5110, 538, 3728, 3028, 4084, 5750, 613, 15947, 2442, 484, 382, 1158, 3287, 754]
HISTORY={'key': [0, 7, 3], 'pct': 49.80263157894737, 'bins': [33, 230, 534, 781, 898, 919, 825, 762, 736, 755, 718, 691, 688, 594, 624, 595, 548, 493, 468, 424, 355, 354, 260, 262, 233, 201, 206, 148, 142, 126, 96, 75, 67, 57, 57, 46, 34, 31, 32, 22, 17, 15, 11, 8, 11, 9, 1, 3, 3, 1, 0, 1], 'edges': [1.181060791015625, 1.2296975942758412, 1.2783343975360577, 1.326971200796274, 1.3756080040564904, 1.4242448073167067, 1.4728816105769231, 1.5215184138371394, 1.5701552170973558, 1.618792020357572, 1.6674288236177885, 1.7160656268780048, 1.7647024301382213, 1.8133392333984375, 1.8619760366586537, 1.9106128399188702, 1.9592496431790867, 2.007886446439303, 2.056523249699519, 2.105160052959736, 2.153796856219952, 2.2024336594801683, 2.2510704627403846, 2.299707266000601, 2.3483440692608175, 2.3969808725210338, 2.44561767578125, 2.4942544790414667, 2.5428912823016825, 2.591528085561899, 2.6401648888221154, 2.6888016920823317, 2.7374384953425484, 2.786075298602764, 2.834712101862981, 2.883348905123197, 2.9319857083834133, 2.98062251164363, 3.0292593149038463, 3.0778961181640625, 3.126532921424279, 3.175169724684495, 3.2238065279447117, 3.272443331204928, 3.321080134465144, 3.369716937725361, 3.418353740985577, 3.4669905442457933, 3.5156273475060096, 3.564264150766226, 3.6129009540264425, 3.6615377572866588, 3.710174560546875], 'quantiles': [1.37197265625, 1.7440948486328125, 2.374746704101563, 3.0012478637695317]}
BASE_SEED=20261213
BASE_HASH='9546c3e8ef3f17e33fd5453b162ab821363b01e3fe6fd4526a214565de3ebac1'
ROUTE_HASH='6f80711cf8074b2adf8fdda56ec79b68b2e8196e14bfd50ec0fbac214208e1a8'
PLAN_HASH='69d0da0ac460077cb942d3bea8c441925303f2d5a8a405966a479165ab587c99'
SLOT_HASH='2fdad45cc786686b9f4d23a20f83ff6e1e93ba5630572a389341255534af95d3'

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

def make(v,seed):
    rng=np.random.default_rng(seed)
    return np.stack([reconstruct(c,rng) for c in distribute(v,4096)])

def assign(base, rng):
    """Swap complete Top8 rows between equally sized sources using rank/expert affinity."""
    affinity = rng.integers(-1000, 1001, size=(32, 256), dtype=np.int32)
    rows = rng.permutation(base.reshape(-1, 8))
    source = np.arange(len(rows)) // 4096
    for percent in (100, 100, 50):
        i, j = rng.permutation(len(rows)).reshape(2, -1)
        s, t = source[i, None], source[j, None]
        gain = (affinity[s, rows[j]] + affinity[t, rows[i]]
                - affinity[s, rows[i]] - affinity[t, rows[j]]).sum(1)
        swap = (gain > 0) & (rng.integers(100, size=len(gain)) < percent)
        rows[i[swap]], rows[j[swap]] = rows[j[swap]], rows[i[swap]]
    return rows.reshape(32, 4096, 8)

def sequence(ids, rng):
    """Order within each source. Preserve all source quotas and every row's Top8 order."""
    out = np.empty_like(ids)
    # Requested overlap 0..4. Scarce matches can force a smaller realized overlap.
    target = np.searchsorted([5, 20, 53, 73, 100], rng.integers(100, size=(4096, 32)),
                             side='right').astype(np.int16)
    for rank, block in enumerate(ids):
        present = np.zeros((256, 4096), np.uint8)
        present[block, np.arange(4096)[:, None]] = 1
        used = np.zeros(4096, bool)
        context = np.zeros(4096, np.int16)
        row = 0
        for j in range(4096):
            out[rank, j] = block[row]
            used[row] = True
            if j == 4095:
                break
            matches = present[block[row]].sum(0, dtype=np.int16)
            # Context decays by ~1/16 per token. Its maximum (1024) only breaks
            # ties between candidates at the same distance from the target.
            score = context - 2000 * np.abs(matches - target[j, rank])
            score[used] = -30000
            row = score.argmax()
            context += matches * 8 - (context >> 4)
            if rng.integers(160) == 0:
                context.fill(0)
        assert used.all()
        # Avoid synchronizing the depletion of candidates at the end of all ranks.
        out[rank] = np.roll(out[rank], int(rng.integers(4096)), axis=0)
    return out

def row_keys(ids):
    return np.sort(np.ascontiguousarray(ids.reshape(-1, 8)).view('V32').ravel())

def _proportional_source_quota(source, destination):
    """Apportion destination rows among outstanding sources, breaking ties by rank."""
    source = np.asarray(source, dtype=np.int64)
    destination = np.asarray(destination, dtype=np.int64)
    ranks, experts = source.shape
    quota = np.zeros((ranks, experts, ranks), dtype=np.int64)
    for e in range(experts):
        remaining = source[:, e].copy()
        total = int(remaining.sum())
        for d in np.flatnonzero(destination[e]):
            demand = int(destination[e, d])
            if demand == total:
                quota[:, e, d] = remaining
                break
            take, residues = np.divmod(remaining * demand, total)
            extra = demand - int(take.sum())
            take[np.argsort(-residues, kind="stable")[:extra]] += 1
            quota[:, e, d] = take
            remaining -= take
            total -= demand
    return quota

def profile(t,C):
    cross=np.arange(32)[:,None]//8!=np.arange(32)[None,:]//8
    hit=(t[:,:-1,:,None]==t[:,1:,None,:]).sum((2,3))
    return dict(mean=hit.mean(),ge3=(hit>=3).mean()*100,hist=np.bincount(hit.ravel(),minlength=9),
      peak=C[cross].max(),cv=C[cross].std()/C[cross].mean()*100,cross=C[cross].sum(),peers=C,
      pair=np.unravel_index(np.where(cross,C,0).argmax(),C.shape),sample=t[:,:10])

def placement(v):
    before=v.reshape(32,8).sum(1)
    bal=before-32768;z=np.zeros((32,32),int);steps=[]
    assert before.max()>32768*1.15
    while bal.max()>0:
        o=int(bal.argmax());d=int(bal.argmin());n=-bal[d]
        assert n>0 and z[o,d]==0
        z[o,d]=n
        steps.append(dict(step=len(steps)+1,owner=o,worker=d,ownerBefore=bal[o],deficit=n,ownerAfter=bal[o]-n))
        bal[o]-=n;bal[d]=0
    assert not bal.any()
    home=np.arange(256)//8
    A=np.zeros((256,32),np.int64);A[np.arange(256),home]=v
    parts=[]
    for o in range(32):
        left=256
        remains=v[o*8:o*8+8].copy()
        while z[o].max()>0:
            d=int(z[o].argmax());j=int(remains.argmax());e=o*8+j
            k=min(remains[j],z[o,d])
            assert k>0
            keep=bool(o//8!=d//8 and k<=left)
            if keep:left-=k
            else:A[e,o]-=k;A[e,d]+=k
            parts.append(dict(owner=o,worker=d,expert=e,rows=k,kept=keep))
            remains[j]-=k;z[o,d]-=k
    after=A.sum(0)
    alloc=[]
    for e in range(256):
        dest=[]
        for d in np.flatnonzero(A[e]):
            others=sorted([j for j in np.flatnonzero(A[:,d]) if j//8!=d],key=lambda j:(-A[j,d],-j))
            slot=e%8 if d==e//8 else 8+others.index(e)
            dest.append([d,A[e,d],slot])
        alloc.append(dest)
    return A,alloc,steps,parts

def sha(x):
    return hashlib.sha256(x).hexdigest()

def route_bytes(a):
    buf=io.BytesIO()
    np.save(buf,a,allow_pickle=False)
    return buf.getvalue()

def fanout(dest):
    # Count distinct target ranks per token, and distinct received tokens per target.
    ordered=np.sort(dest,axis=2)
    first=np.ones_like(ordered,dtype=bool)
    first[:,:,1:]=ordered[:,:,1:]!=ordered[:,:,:-1]
    return np.bincount(first.sum(2).ravel(),minlength=9)[1:],np.bincount(ordered[first],minlength=32)

def main():
    ap=argparse.ArgumentParser(description="Regenerate the frozen EP32 P50corr Top8 and all physical routes.")
    ap.add_argument('--out',type=Path,default=Path('p50_output'),help='Use a new or empty output directory')
    ap.add_argument('--csv',action='store_true',help='Also export all 1,048,576 routes as CSV')
    ap.add_argument('--token',nargs=2,type=int,default=(0,1698),metavar=('SOURCE','TOKEN'))
    args=ap.parse_args()
    if not __debug__:ap.error('Run without -O or -OO to keep validation enabled.')
    s0,t0=args.token
    if not (0<=s0<R and 0<=t0<M):ap.error('Expected source 0..31 and token 0..4095')
    D=args.out
    if D.exists() and (not D.is_dir() or any(D.iterdir())):ap.error('Use a new or empty --out directory')
    print('P50corr: regenerating 32 x 4096 x 8 routes...',flush=True)
    x=np.array(RAW,np.int64)
    assert x.shape==(384,) and x.sum()==1572864
    v=project(x,M)
    old=make(v,BASE_SEED)
    assert sha(route_bytes(old))==BASE_HASH,'Base Top8 differs. Use NumPy 2.5.5.'
    rng=np.random.default_rng(20261216)
    ids=sequence(assign(old,rng),rng)
    equal(row_keys(old),row_keys(ids))
    raw=route_bytes(ids)
    assert sha(raw)==ROUTE_HASH,'P50corr Top8 differs. Use NumPy 2.5.5.'
    S=count_routes(ids,M)
    equal(S.sum(0),v)
    A,alloc,steps,parts=placement(v)
    q=_proportional_source_quota(S,A)
    equal(q.sum(0),A)
    equal(q.sum(2),S)
    before=v.reshape(R,8).sum(1)
    after=A.sum(0)
    assert after.max()<=CAPACITY
    home=ids//8
    off=S.reshape(R,R,8).sum(2)
    p2l=np.full((R,16),-1,np.int32)
    p2l[:,:8]=np.arange(E).reshape(R,8)
    execution=np.zeros_like(p2l)
    lookup=np.full((E,R),-1,np.int32)
    for e,locations in enumerate(alloc):
        for d,rows,j in locations:
            assert execution[d,j]==0
            p2l[d,j]=e
            execution[d,j]=rows
            lookup[e,d]=16*d+j
    copies=p2l[:,8:]
    equal(execution.sum(1),after)
    assert sha(p2l.astype('<i4').tobytes()+execution.astype('<i4').tobytes())==SLOT_HASH
    digest=hashlib.sha256(np.asarray([1,R,E,8,8,CAPACITY],dtype='<i8').tobytes())
    for a in (S,copies,q,execution):
        digest.update(a.astype('<i4').tobytes())
    assert digest.hexdigest()==PLAN_HASH,'Plan differs from recorded e2d0e38 snapshot'
    # Each source consumes its quota in token-major, then TopK-major order.
    physical=np.empty_like(ids)
    for s,block in enumerate(ids):
        flat=block.ravel()
        order=np.argsort(flat,kind='stable')
        dest=np.repeat(np.tile(np.arange(R),E),q[s].ravel())
        physical[s].ravel()[order]=lookup[flat[order],dest]
        equal(np.bincount(flat*R+physical[s].ravel()//16,minlength=E*R).reshape(E,R),q[s])
    assert physical.min()>=0
    equal(p2l.ravel()[physical],ids)
    equal(np.bincount(physical.ravel(),minlength=512).reshape(R,16),execution)
    dst=physical//16
    slot=physical%16
    moved=(home!=dst).sum(2)
    assert moved.sum()==136511
    h0,u0=fanout(home)
    h1,u1=fanout(dst)
    oldQ=_proportional_source_quota(count_routes(old,M),A)
    data=dict(**HISTORY,raw=x,v=v,before=before,after=after,steps=steps,parts=parts,
        alloc=alloc,quota=[[[d,q[s,e,d]] for d,rows,j in alloc[e]] for e in range(E) for s in range(R)],
        old=profile(old,oldQ.sum(1)),new=profile(ids,q.sum(1)),off=off,sha=ROUTE_HASH,
        logical=base64.b64encode(ids.astype('u1').tobytes()).decode(),
        physical=base64.b64encode(physical.astype('<u2').tobytes()).decode(),
        execRows=execution,p2l=p2l,fan0=h0,fan1=h1,unique0=u0,unique1=u1,
        moves=np.bincount(moved.ravel(),minlength=9),plan=PLAN_HASH)
    D.mkdir(parents=True,exist_ok=True)
    (D/'dev_p50_corr.npy').write_bytes(raw)
    np.save(D/'physical_ids.npy',physical)
    np.savez_compressed(D/'distribution.npz',source_counts=S,global_counts=v,allocation_cpu=A,
        peer_rows_off=off,peer_rows_on_cpu=q.sum(1),source_quota=q,replica_copies=copies,
        slot_expert=p2l,slot_rows=execution,owner_rank=home.astype('u1'),exec_rank=dst.astype('u1'),
        exec_slot=slot.astype('u1'),moved_per_token=moved.astype('u1'),fanout_off=h0,fanout_on=h1)
    def write(name,header,rows):
        with (D/name).open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.writer(f)
            w.writerow(header)
            w.writerows(rows)
    write('ranks.csv',['rank','rows_off','rows_on','distinct_tokens_off','distinct_tokens_on','guest_rows','donated_rows'],
       ((r,before[r],after[r],u0[r],u1[r],execution[r,8:].sum(),before[r]-execution[r,:8].sum()) for r in range(R)))
    write('slots.csv',['rank','slot','physical_id','logical_expert','owner','rows'],
       ((r,j,16*r+j,p2l[r,j],p2l[r,j]//8,execution[r,j]) for r,j in np.ndindex(R,16)))
    write('experts.csv',['expert','owner','total','exec_rank','slot','rows'],
       ((e,e//8,v[e],r,j,n) for e,loc in enumerate(alloc) for r,n,j in loc))
    write('quota.csv',['source','expert','exec_rank','exec_slot','rows'],
       ((s,e,r,lookup[e,r]%16,q[s,e,r]) for s,e,r in zip(*np.nonzero(q))))
    write('peers.csv',['source','target','rows_off','rows_on'],
       ((s,r,off[s,r],data['new']['peers'][s,r]) for s,r in np.ndindex(R,R)))
    for name,a in [('steps',steps),('moves',parts)]:
        write(name+'.csv',a[0].keys(),(z.values() for z in a))
    def token(s,t):
        return [[s,t,k,ids[s,t,k],home[s,t,k],ids[s,t,k]%8,dst[s,t,k],slot[s,t,k],physical[s,t,k]] for k in range(8)]
    header=['source','token','k','expert','owner','home_slot','exec_rank','exec_slot','physical_id']
    write('example.csv',header,token(s0,t0))
    if args.csv:
        write('routes.csv',header,(row for s,t in np.ndindex(R,M) for row in token(s,t)))
    page=TEMPLATE.replace('/*DATA*/',json.dumps(data,default=lambda a:a.tolist(),separators=(',',':')))
    (D/'P50_replay.html').write_text(page,encoding='utf8')
    report=dict(case='dev_p50_corr',benchmark='30ce280',operator='e2d0e38',capacity=CAPACITY,
        route_sha256=ROUTE_HASH,plan_digest=PLAN_HASH,slot_digest=SLOT_HASH,
        physical_npy_cpu_sha256=sha((D/'physical_ids.npy').read_bytes()),routes=ids.size,
        moved_rows=int(moved.sum()),affected_tokens=int((moved>0).sum()),replicas=int((copies>=0).sum()))
    (D/'validation.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    print(json.dumps(report,indent=2))
    print('source token k expert owner home_slot exec_rank exec_slot physical_id')
    for row in token(s0,t0):print(*row)
    print('Open',D/'P50_replay.html')


TEMPLATE=r'''<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>P50 到底长什么样 · EP32 MoonEP</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f1f4f6;color:#172d3a;font:15px/1.6 "Segoe UI","Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
:root{--teal:#00796f;--red:#b84b24;--blue:#426ba9;--line:#d9e2e5;--sub:#536977}
header{background:#102d3b;color:white}header>div,main,nav{max-width:1350px;margin:auto;padding:18px 30px}
.flex{display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap}
h1,h2,h3,p{margin:0}h1{font-size:29px;letter-spacing:.03em}h2{font-size:18px}h3{font-size:16px}
header p{color:#c3d9e2;text-align:right;font-size:14px}header small{color:#7bdfc6;font-weight:bold;letter-spacing:.13em}
small,.sub{font-size:13px;color:var(--sub)}.sub{margin-top:4px}nav{display:flex;gap:7px;overflow:auto;padding-block:0}nav button{white-space:nowrap;padding:13px 18px;color:#c1d4db;border-radius:8px 8px 0 0;background:none;border:0;font-weight:bold}nav button.active{background:#f1f4f6;color:var(--teal)}
button,select{border:1px solid #c6d5da;border-radius:7px;background:white;font:inherit;padding:5px 10px;color:inherit;cursor:pointer}
button:hover,button.on{color:var(--teal);background:#e1f3ee;border-color:#71baab}button:focus-visible,select:focus-visible{outline:3px solid #fabe50}
main{padding-top:18px}section{display:grid;gap:15px}section[hidden]{display:none}
article,.stat{background:#fff;border:1px solid var(--line);border-radius:12px;padding:17px 20px;min-width:0}
.stats{display:grid;grid-template-columns:repeat(4,1fr);gap:12px}.stat{padding:12px 18px}.stat b{display:block;font-size:26px;line-height:1.4;letter-spacing:.01em}
.red{color:var(--red)}.teal{color:var(--teal)}.blue{color:var(--blue)}.toggle button{font-size:13px;margin-left:5px}
.legend{font-size:13px;display:flex;gap:18px;align-items:center;flex-wrap:wrap}.legend i{display:inline-block;width:11px;height:11px;border-radius:3px;margin-right:5px}
svg{display:block;width:100%;height:auto}svg text{font-size:12px;fill:#506978;font-family:inherit}
.chart{overflow-x:auto}.chart svg{min-width:820px}
g.pick{cursor:pointer}g.pick:hover .hit,g.pick:focus .hit{fill:#e2f3f0}
.cols{display:grid;grid-template-columns:minmax(0,1.08fr) minmax(0,1fr);gap:14px}
.note{padding:10px 14px;border-radius:7px;background:#eaf5f2;color:#175a53;font-size:14px;line-height:1.65}
.note.amber{color:#82461b;background:#fff2e2}
.pad{margin-top:12px}.tiny{font-size:12px}.scroll{overflow:auto}
table{border-collapse:collapse;width:100%;font-size:14px;text-align:right;white-space:nowrap}th,td{padding:6px 8px;border-bottom:1px solid #e5ebed}th{background:#f2f6f7;color:#526a74;font-weight:500}th:first-child,td:first-child{text-align:left}td button{padding:1px 6px;font-size:13px}
.step{padding:10px 0;display:flex;gap:10px;align-items:center}.step input{flex:1;accent-color:var(--teal);min-width:75px}
.chips{display:flex;align-items:center;gap:6px;flex-wrap:wrap}.chips span,.badge{background:#edf2f4;color:#284657;padding:3px 8px;border-radius:5px;font-size:13px}
.chips .same{background:#c8efe3;color:#005a4b;font-weight:bold}.tip{background:#edf3fc;color:#244a76;border-radius:8px;padding:12px 16px}
.flow{display:flex;gap:6px;align-items:center;margin-block:12px;flex-wrap:wrap}.flow>div{flex:1;min-width:115px;padding:11px;background:#edf4f6;border-radius:8px}.flow b{display:block;font-size:20px}
.stacked{display:flex;border-radius:6px;overflow:hidden;height:32px;margin-block:12px;color:white;font-size:13px;text-align:center;line-height:32px}
.matrix{display:grid;grid-template-columns:repeat(33,1fr);min-width:455px;gap:1px;font:10px/1 Consolas,monospace;align-items:center;text-align:center}
.matrix button{border:none;border-radius:1px;aspect-ratio:1;padding:0;width:100%}.matrix button:hover,.matrix button.sel{outline:2px solid #142d40;z-index:1}
footer{font-size:12px;color:var(--sub);margin-top:14px;word-break:break-all}
@media(max-width:870px){.cols,.stats{grid-template-columns:1fr 1fr}.cols{grid-template-columns:100%}main,header>div,nav{padding-inline:12px}article,.stat{padding:13px}header p{text-align:left}h1{font-size:23px}.stat b{font-size:21px}.legend{gap:9px}nav button{padding:10px;font-size:14px}}
#slotsView{display:grid;grid-template-columns:repeat(auto-fit,minmax(116px,1fr));gap:6px;margin:14px 0}#slotsView button:disabled{color:#8b999e;background:#f5f7f8;cursor:default}
.mini{display:grid;grid-template-columns:20px 1fr 112px;align-items:center;font-size:13px;height:26px;gap:6px}.mini span:last-child{text-align:right}.mini i{display:block;background:#00796f;height:6px;border-radius:2px;margin:2px 0}#ti{font:inherit;padding:5px 9px;width:88px;border:1px solid #98b4bd;border-radius:7px}
</style></head><body>
<header><div class="flex"><div><small>PANGU　 /　 200B　 ·　 EP32　 ·　 MXFP8</small><h1>从一帧 P50 看懂 MoonEP 怎样分配负载</h1></div>
<p>dev_p50_corr　·　2026 年 12 月 13 日<br>32 卡 × 4,096 token × Top8　·　256 个路由专家</p></div>
<nav id="nav"><button>01　均衡前后</button><button>02　P50 怎么来</button><button>03　Planner 逐步回放</button><button>04　逐 token 查询</button><button>05　卡间流量</button><button>06　Token 分布与槽位</button></nav></header>
<main>
<section id="tab0"><div class="flex tip"><b>131,072 个 token · 1,048,576 条路由 · 全量可查</b><div class="chips"><button onclick="inspectToken(0,1698)">查任意 Top8</button><button onclick="tab(5)">看 token 分布与物理槽 →</button></div></div>
<div class="stats">
<div class="stat"><small>固定归属 · 峰均比</small><b class="red">1.742×</b><small>R16 最重，57,075 行</small></div>
<div class="stat"><small>MoonEP · 峰均比</small><b class="teal">1.005×</b><small>R25 最重，32,928 行</small></div>
<div class="stat"><small>改由其他卡执行</small><b>136,511 行</b><small>路由总量的 13.02%</small></div>
<div class="stat"><small>新增专家执行位置</small><b>28 个</b><small>22 个跨机，6 个同机</small></div>
</div>
<article>
<div class="flex"><h2>每张卡实际要计算多少行</h2><div class="legend"><span><i style="background:#e28b58"></i>固定归属</span><span><i style="background:#008577"></i>MoonEP 分配</span><span>┄ 平均 32,768</span></div></div>
<div class="sub">点选任意卡，下方查看原属专家、转出和接入。每个 token 贡献 8 行。图中未计各卡相同的 4,096 行共享专家。</div>
<div class="chart" id="chart"></div>
<div class="note" id="balance"></div>
</article>
<div class="cols">
<article><div class="flex"><h2 id="experttitle"></h2><select id="rank" aria-label="查看 rank"></select></div>
<div id="local" class="pad"></div><p class="sub">橙色段为交给其他卡的行，绿色段留在本卡。点击专家编号查看来源配额。</p></article>
<article><div class="flex"><h2 id="movetitle"></h2><button class="tiny" onclick="tab(2)">逐步看分配 →</button></div>
<div id="moves" class="scroll pad"></div><div id="owner" class="note amber pad"></div></article>
</div>
</section>
<section id="tab1" hidden>
<article><h2>这条 P50 在 15,200 条盘古记录中的位置</h2>
<p class="sub">每条记录投影到 EP32 后，取最重原属卡行数 ÷ 32,768。橙线为本帧，柱高是落在该区间的记录数。</p>
<div id="hist"></div>
<div class="note">本帧的峰均比为 1.74179，全部记录中有 <b>49.80%</b> 不超过它。这里 P50 表示偏载程度接近中位数。性能表里的耗时 P50 则是 30 次采样的中位数。</div>
</article>
<div class="cols"><article><h2>第一步　从 384 个专家缩到 256 个</h2>
<p class="sub">8 个记录 rank × 100 次迭代 × 19 层。选取记录 rank 0、迭代编号 7、第 3 层，microbatch 0。记录 rank 不能当成发送卡。</p>
<div class="flow"><div><small>日志专家计数</small><b>1,572,864</b>384 个专家</div>→<div><small>虚拟分组</small><b>32 × 12</b>每组 4 个三元组</div>→<div><small>目标分布</small><b>1,048,576</b>32 × 8 个专家</div></div>
<div class="flex"><h3>任选一组查看 12 → 8</h3><select id="rawRank" aria-label="投影原始组"></select></div>
<div id="projection" class="scroll pad"></div>
<p class="sub">连续三个计数 a、b、c 合成 (2a+b)/3 和 (b+2c)/3。先给 32 个组分整数总量，再给组内专家按余数从大到小补足。每组缩至原来的约 2/3。</p>
</article><article><h2>第二步　重构 Top8，再校准顺序和来源</h2>
<p class="sub">原日志只有专家计数。先近似均摊给 32 个来源，构造每行不重复的 Top8。再按来源偏好交换完整行，最后在每张卡内重排相邻 token，保留行内顺序。</p>
<div id="comparison" class="pad scroll"></div>
<div class="pad flex"><h3>相邻 token 选择了哪些专家</h3><select id="sampleRank" aria-label="相邻 token 来源"></select></div>
<div id="samples"></div>
<div class="note pad">绿色编号为相邻两行共同选择的专家。新旧两帧的 Top8 行集合、全局专家计数和 MoonEP 分配矩阵完全相同，卡间流量和局部性发生变化。</div></article></div>
</section>
<section id="tab2" hidden>
<article>
<div class="flex"><h2>① 先决定每个原属卡应该分出多少行</h2><span class="badge">device / proportional · 设备端贪心</span></div>
<p class="sub">初始差额 = 该卡的 8 个专家总行数 − 32,768。固定归属或峰值在容量内且不超过 1.15 倍平均时可直接旁路。本帧 1.742 倍，进入均衡。</p>
<div class="step"><button id="minus">上一步</button><input type="range" min="0" max="31" id="step" value="1" aria-label="分配步骤"><b id="counter"></b><button id="plus">下一步</button><button onclick="jump(31)">末步</button></div>
<div id="stepText" class="note"></div><div id="quotaChart" class="chart"></div>
<div class="flex"><p class="sub">柱形为本步之后的剩余差额。红色需要分出，绿色还有余量。相同差额取较小卡号。</p><button onclick="jump(14)" id="over">看一次超额分出</button></div></article>
<div class="cols"><article><h2>② 对每个原属卡，按配额拆专家</h2>
<p class="sub">先做完全部 31 步配额。每个原属卡独立选择最大剩余目的配额和最大剩余本地专家，取二者较小值。下表展示所选步骤最终用到的片段。</p><div id="piece" class="pad"></div></article>
<article><h2>③ 小片段可留在原属卡</h2><p class="sub">这组规格每个原属卡累计可保留 256 行跨机小片段。只有整段放得下才保留，保留行不会再次参与拆分。</p>
<div id="kept" class="scroll pad"></div>
<div class="note pad">31 次目的配额共 136,996 行，实际拆成 33 段。5 段共 485 行留在原处，最终产生 28 个外部执行位置，迁出 136,511 行。</div></article></div>
</section>
<section id="tab3" hidden>
<article>
<div class="flex"><h2>追踪一个 token 的 8 条路由</h2><div class="chips"><select id="ts" aria-label="来源卡"></select><label>token <input id="ti" type="number" min="0" max="4095" value="1698"></label><button onclick="trace()">查询</button><button onclick="inspectToken(0,1698)">R0 · 1698</button><button onclick="inspectToken(0,1699)">R0 · 1699</button></div></div>
<p class="sub">选择任意来源卡，输入 0–4095。试着对比 R0 的 1698 和 1699，观察 E145 从 R5 切换到 R12。点击执行卡可反查物理槽。次序为该专家在本来源内第几次出现，从 1 开始。点专家编号可查看下方分配依据。</p>
<div id="trace" class="pad scroll"></div></article>
<article><div class="flex"><h2>④ 执行位置确定后，按来源比例分配每条路由</h2><div class="chips"><button onclick="expert(145)">最热 E145</button><button onclick="expert(128)">E128</button><button onclick="expert(163)">E163</button><select id="expert" aria-label="选择专家"></select></div></div>
<p class="sub">来源卡有原始 token。原属卡持有训练权重。执行卡实际完成该专家的一部分计算。一个原属卡可以委托多张卡，一个来源也可以发向多个目的地。</p>
<div id="dest"></div><div id="qIntro" class="note"></div></article>
<div class="cols"><article><div class="flex"><h2>某个来源的分配过程</h2><select id="source" aria-label="来源卡"></select></div><div id="quota" class="pad"></div>
<p class="sub">每个目的按卡号升序处理。把各来源剩余量乘以该目的需求，再除以专家剩余总量，先取整数部分，缺额按余数由大到小补齐。同余数时小卡号优先，最后一个目的接收余量。</p>
<div class="tip pad">专家 ID 和 Top8 权重语义不变。来源按该专家的出现次序和累计配额边界改写物理目的。执行卡的本地槽为 0–7，外部槽为 8–15。共享专家单独本地计算。</div>
<h3 class="pad">执行结束后</h3><p class="sub">副本要读原属权重，前向输出返回来源卡。反向 dX、dP 回来源卡，外部 dW 分量回到原属卡汇总。一个专家即使在原属卡分到 0 行，权重归属仍保留。</p></article>
<article><h2>32 个来源的逐卡配额</h2><div id="allq" class="scroll pad" style="max-height:550px"></div></article></div>
</section>
<section id="tab4" hidden>
<article><div class="flex"><h2>来源卡 → 实际执行卡</h2><select id="peer" aria-label="切换路由"><option value="new">校准 P50 · ON</option><option value="old">原 P50 · ON</option><option value="off">校准 P50 · 固定归属</option></select></div>
<p class="sub">每行代表一张来源卡，每列代表一张执行卡。深色表示更多路由行。每 8 卡划为一台机器，蓝色块属于同机。三个视图使用相同色标。</p></article>
<div class="cols"><article><div class="scroll"><div id="matrix" class="matrix"></div></div><div class="flex sub"><span>0 行</span><span style="height:10px;background:linear-gradient(90deg,#f1f6fa,#006b66);flex:1"></span><span>≥ 2,100 行</span></div></article>
<article><h2 id="edge"></h2><div id="edgeStats"></div><div id="edgeParts" class="scroll pad" style="max-height:440px"></div>
<p class="sub">这里只统计 Top8 路由行。跨机数据还包括副本权重和反向梯度等，图中行数不能直接等同链路字节数。</p></article></div>
</section>
<section id="tab5" hidden>
<article><div class="flex"><h2>哪些 token 换了执行卡？</h2><button onclick="inspectToken(0,1698)">追踪 R0 · token 1698 →</button></div>
<p class="sub">一个 token 有 8 条路由。只要其中一条由其他卡代算，就计入受影响的 token。逻辑专家及 Top8 顺序保持不变。</p>
<div class="flow"><div><small>全部输入 token</small><b>131,072</b>32 × 4,096</div><div><small>至少一条路由换卡</small><b class="teal">89,087</b>67.97% 的 token</div><div><small>更换执行卡的路由</small><b class="red">136,511</b>13.02% 的路由</div><div><small>实际使用的副本</small><b>28</b>跨节点 22 个</div></div>
<div class="cols"><div><h3>每个 token 换了几条路由</h3><div id="histMove"></div></div>
<div><h3>每个 token 送到几张不同的卡</h3><small>灰色为固定归属，青色为 MoonEP。按目的卡去重。</small><div id="histFan"></div></div></div>
</article>
<article><div class="flex"><h2>从执行卡反查专家和 token</h2><select id="worker" aria-label="执行卡"></select></div>
<div id="destInfo" class="tip pad"></div><div id="slotsView"></div>
<p class="sub">点选物理槽查看来源。槽 0–7 是原属专家，8–15 是副本槽。一个 token 命中同卡多个专家时，去重 token 只计一次。</p>
<div id="reverse" class="pad"></div></article>
</section>
<footer>2026-12-13 · e2d0e38 · 计划摘要与 32 卡实测快照一致。逐 token 的执行卡和槽由 CPU 按比例配额重建，未逐条采集设备路由。<br>冻结路由 SHA256　<span id="sha"></span><br>CPU 复算 · 使用与历史 EP32 采样一致的 dev_p50_corr.npy。卡号、专家号、槽号从 0 开始。真实日志提供计数，来源与逐 token 路由由脚本合成。</footer>
</main>
<script>
const d=/*DATA*/;
const el=k=>document.getElementById(k),n=v=>v.toLocaleString('en-US'),sum=a=>a.reduce((x,y)=>x+y,0),arr=k=>Array.from({length:k},(_,i)=>i),r=i=>'R'+i;
const R=arr(32),palette=['#00796f','#3d65a5','#b45127','#704892','#226c81','#955834','#8a4e65','#43515f'];
const tab=i=>{arr(6).forEach(j=>{el('tab'+j).hidden=i!==j;el('nav').children[j].className=i===j?'active':''});window.scrollTo(0,0)};
arr(6).forEach(i=>el('nav').children[i].onclick=()=>tab(i));
const table=(h,a)=>'<table><thead><tr>'+h.map(k=>'<th>'+k+'</th>').join('')+'</tr></thead><tbody>'+a.map(v=>'<tr>'+v.map(x=>'<td>'+x+'</td>').join('')+'</tr>').join('')+'</tbody></table>';
const options=(size,prefix)=>arr(size).map(i=>'<option value="'+i+'">'+prefix+i+'</option>').join('');
for(let k of ['rank','source','rawRank','sampleRank'])el(k).innerHTML=options(32,'R');
el('expert').innerHTML=options(256,'E');
const svg=(w,h,s)=>'<svg viewBox="0 0 '+w+' '+h+'" xmlns="http://www.w3.org/2000/svg">'+s+'</svg>';
const txt=(x,y,t,a='middle',c='')=>'<text x="'+x+'" y="'+y+'" text-anchor="'+a+'" style="'+c+'">'+t+'</text>';
const rect=(x,y,w,h,c,extra='')=>'<rect x="'+x+'" y="'+y+'" width="'+w+'" height="'+h+'" rx="2" fill="'+c+'" '+extra+'/>';
const line=(x,y,z,b,c='#dce4e7',dash='')=>'<line x1="'+x+'" y1="'+y+'" x2="'+z+'" y2="'+b+'" stroke="'+c+'" stroke-dasharray="'+dash+'"/>';
const tag=e=>'<button onclick="expert('+e+')">E'+e+'</button>';
const active=d.parts.filter(p=>!p.kept);
function drawRank(i){
 el('rank').value=i;
 let s='',y=v=>222-v*191/60000;
 for(let t of [0,16000,32768,48000,60000])s+=line(58,y(t),1204,y(t))+txt(51,y(t)+4,n(t),'end');
 for(let j of R){
 let a=60+j*35.7,f=d.before[j],g=d.after[j];
 s+='<g class="pick" role="button" tabindex="0" aria-label="R'+j+'" onclick="drawRank('+j+')" onkeydown="if(event.key===\'Enter\')drawRank('+j+')"><title>R'+j+'　'+n(f)+' → '+n(g)+'</title>';
 s+=rect(a,12,35,236,i===j?'#e9f2f4':'transparent','class="hit"')+rect(a+5,y(f),12,222-y(f),'#e28b58')+rect(a+18,y(g),12,222-y(g),'#008577')+txt(a+17,239,'R'+j,'middle',i===j?'font-weight:bold;fill:#103c43':'');
 if(j===16||i===j&&f>=g&&Math.abs(j-16)>1)s+=txt(a+17,y(Math.max(f,g))-6,n(f),'middle','font-weight:bold;fill:#95431c');
 s+='</g>';
 }
 for(let j of arr(4))s+=rect(60+j*285.6,252,282,23,'#f0f5f7')+txt(201+j*285.6,268,'节点 '+(j+1)+'　·　R'+j*8+' – R'+(j*8+7));
 el('chart').innerHTML=svg(1215,282,s+line(58,y(32768),1204,y(32768),'#19495a','5 4'));
 let out=active.filter(p=>p.owner===i),inc=active.filter(p=>p.worker===i),a=sum(out.map(p=>p.rows)),b=sum(inc.map(p=>p.rows));
 el('balance').innerHTML='<b>R'+i+'</b>　原属 '+n(d.before[i])+'　−　分出 <b class="red">'+n(a)+'</b>　＋　接入 <b class="blue">'+n(b)+'</b>　＝　实际计算 <b>'+n(d.after[i])+' 行</b>。'+(a&&b?'这张卡既分出工作，也替其他卡计算。':'');
 el('experttitle').textContent='R'+i+' 的 8 个原属专家';
 el('local').innerHTML=table(['专家','原始','分出 / 留下','留下'],arr(8).map(j=>{let e=i*8+j,t=d.v[e],keep=d.alloc[e].find(x=>x[0]===i)?.[1]||0;
 return [tag(e),n(t),'<div style="display:flex;width:100%;min-width:80px"><i style="height:12px;background:#e28b58;width:'+100*(t-keep)/19458+'%"></i><i style="background:#008577;width:'+100*keep/19458+'%"></i></div>',n(keep)]}));
 el('movetitle').textContent='R'+i+' 的执行位置变化';
 el('moves').innerHTML=table(['原属 → 执行','专家','行数','位置'],out.concat(inc).map(p=>[r(p.owner)+' → '+r(p.worker),tag(p.expert),n(p.rows),(p.owner>>3)===(p.worker>>3)?'同机':'跨机']));
 el('owner').textContent='R'+i+' 要收回 '+out.length+' 份外部专家梯度，承担 '+inc.length+' 个外部专家槽。'+(i===16?'E128 的 18,236 行拆给 R15 计算 15,621 行，原地保留 2,615 行。':'行数均衡后，每张卡承担的副本传输和归并工作仍可能不同。');
}
el('rank').onchange=()=>drawRank(+el('rank').value);
function hist(){
 const peak=57075/32768,W=1110,x=v=>55+(v-d.edges[0])/(d.edges.at(-1)-d.edges[0])*W,top=Math.max(...d.bins);
 let s='';
 d.bins.forEach((v,i)=>{const a=x(d.edges[i]),h=v/top*134;s+='<g><title>'+d.edges[i].toFixed(2)+' – '+d.edges[i+1].toFixed(2)+' 倍　'+v+' 条</title>'+rect(a,176-h,W/52-2,h,'#79b3ad')+'</g>'});
 for(let v of [0,Math.round(top/2),top])s+=txt(48,180-v/top*134,n(v),'end');
 for(let v=1.25;v<d.edges.at(-1);v+=.5)if(v>=d.edges[0])s+=txt(x(v),195,v.toFixed(2)+'×');
 for(let [t,label,c]of [[peak,'本帧 1.742×','#b84b24'],[d.quantiles[2],'P90  '+d.quantiles[2].toFixed(3)+'×','#355d9e']])s+=line(x(t),27,x(t),177,c)+txt(x(t),20,label,'middle','font-size:15px;fill:'+c+';font-weight:600');
 el('hist').innerHTML=svg(1200,205,s);
 el('comparison').innerHTML=table(['指标','旧 P50','校准 P50'],[['跨机卡对最大行数',n(d.old.peak),n(d.new.peak)],['跨机卡对变异系数',d.old.cv.toFixed(2)+'%',d.new.cv.toFixed(2)+'%'],['相邻 Top8 平均交集',d.old.mean.toFixed(3),d.new.mean.toFixed(3)],['共享至少 3 个专家',d.old.ge3.toFixed(2)+'%',d.new.ge3.toFixed(2)+'%']]);
}
function projection(){
 const i=+el('rawRank').value;
 el('projection').innerHTML=table(['原专家范围','原始三元组','新专家','投影计数'],arr(4).map(j=>{let t=i*12+j*3,a=i*8+j*2;return ['E'+t+'–'+(t+2),d.raw.slice(t,t+3).map(n).join(' / '),'E'+a+'–'+(a+1),d.v.slice(a,a+2).map(n).join(' / ')]}))+ '<p class="note pad">R'+i+'　'+n(sum(d.raw.slice(12*i,12*i+12)))+' 行 → '+n(d.before[i])+' 行</p>';
}
function samples(){
 let i=+el('sampleRank').value;
 el('samples').innerHTML=['old','new'].map((m,j)=>{let t=d[m].sample[i];return '<p class="sub">'+(j?'校准':'原始合成')+' P50 · 前两个 token</p>'+t.slice(0,2).map((a,w)=>'<div class="chips" style="margin:4px 0">'+a.map(e=>'<span class="'+(t[1-w].includes(e)?'same':'')+'">'+e+'</span>').join('')+'</div>').join('')}).join('');
}
el('sampleRank').onchange=samples;el('rawRank').onchange=projection;

function jump(k){
 k=Math.max(0,Math.min(k,31));el('step').value=k;el('counter').textContent=k+' / 31';
 let diff=d.before.map(v=>v-32768);
 for(let t of d.steps.slice(0,k)){diff[t.owner]-=t.deficit;diff[t.worker]+=t.deficit}
 let t=d.steps[k-1];
 el('stepText').innerHTML=k?'<b>第 '+k+' 步　R'+t.owner+' → R'+t.worker+'</b>　R'+t.owner+' 多 '+n(t.ownerBefore)+' 行，R'+t.worker+' 缺 '+n(t.deficit)+' 行。一次填满缺口，R'+t.owner+(t.ownerAfter<0?' 变成缺 '+n(-t.ownerAfter)+' 行，可再由别的卡补入。':' 还多 '+n(t.ownerAfter)+' 行。'):'所有卡的初始差额。R16 多 24,307 行，R15 缺 15,621 行。';
 let s='',peak=Math.max(256,...diff.map(Math.abs));
 for(let j of R){
  let a=50+j*36,h=100*Math.abs(diff[j])/peak;
  if(t&&[t.owner,t.worker].includes(j))s+=rect(a,8,34,264,'#eaf2fd');
  s+='<g><title>R'+j+'　'+n(diff[j])+'</title>'+rect(a+6,diff[j]>0?140-h:140,22,h,diff[j]>0?'#d77543':'#008577')+txt(a+17,270,'R'+j);
  if(Math.abs(diff[j])===peak||t&&[t.owner,t.worker].includes(j))s+=txt(a+17,diff[j]>=0?131-h:157+h,n(diff[j]),'middle','font-weight:600;fill:#1c3d57');
  s+='</g>';
 }
 el('quotaChart').innerHTML=svg(1215,280,s+line(46,140,1201,140,'#627583')+txt(39,144,'0','end'));
 const parts=t?d.parts.filter(p=>p.owner===t.owner&&p.worker===t.worker):[];
 el('piece').innerHTML=table(['专家','配额行数','实际安排'],parts.map(p=>[tag(p.expert),n(p.rows),p.kept?'留在 R'+p.owner:'移给 R'+p.worker]))+'<p class="note pad">'+(!k?'点下一步查看第一次拆分。':k===1?'R16 最重专家 E128 有 18,236 行。R15 接 15,621 行，原卡留 2,615 行。':k===2?'R19 的 E152 全部交给 R6 仍不够，再从 E153 分出 3,515 行。':'目的配额和实际搬迁分两步计算。跨机小片段可能原地保留。')+'</p>';
}
el('minus').onclick=()=>jump(+el('step').value-1);el('plus').onclick=()=>jump(+el('step').value+1);
el('step').oninput=()=>jump(+el('step').value);
el('over').onclick=()=>jump(d.steps.find(t=>t.ownerAfter<0).step);
el('kept').innerHTML=table(['原属 → 拟执行','专家','保留行数'],d.parts.filter(p=>p.kept).map(p=>[r(p.owner)+' → '+r(p.worker),tag(p.expert),n(p.rows)]));
function expert(e){el('expert').value=e;showQ();tab(3);el('expert').closest('article').scrollIntoView()}
const decode=x=>Uint8Array.from(atob(x),c=>c.charCodeAt(0));
const logical=decode(d.logical), encoded=decode(d.physical);
const phys=i=>encoded[2*i]+256*encoded[2*i+1];
function inspectToken(s,t){
 el('ts').value=s;el('ti').value=t;trace();tab(3);
}
function trace(){
 const s=+el('ts').value,i=Math.max(0,Math.min(4095,Math.floor(+el('ti').value||0)));
 el('ti').value=i;
 const b=(s*4096+i)*8,es=Array.from(logical.slice(b,b+8)),ord=new Uint16Array(256);
 for(let j=s*32768;j<b;j++)ord[logical[j]]++;
 const ps=arr(8).map(k=>phys(b+k));
 el('trace').innerHTML=table(['Top','逻辑专家','来源内次序','原属卡 / 槽','执行卡 / 槽','物理 ID','执行位置'],es.map((e,k)=>{
 let a=e>>3,z=ps[k]>>4,slot=ps[k]%16;
 return [k+1,'<button onclick="focusExpert('+s+','+e+')">E'+e+'</button>',ord[e]+1,r(a)+' / '+e%8,
 '<button onclick="openSlot('+z+','+slot+')" class="'+(z===a?'':'on')+'">'+r(z)+' / '+slot+'</button>',ps[k],z===a?'原属卡':(z>>3)===(a>>3)?'同机副本':'跨机副本']
 }))+'<p class="sub">来源 R'+s+' · token '+i+'　共享专家在来源卡单独计算。物理 ID = 执行卡 × 16 + 槽号。</p>';
}
function focusExpert(s,e){el('source').value=s;expert(e)}
function openSlot(w,j){el('worker').value=w;tab(5);displaySlot(j);el('worker').scrollIntoView({block:'center'})}
function displaySlot(j){
 const w=+el('worker').value,rows=d.execRows[w],labels=d.p2l[w];
 el('destInfo').textContent='R'+w+'　路由行数 '+n(d.before[w])+' → '+n(d.after[w])+'　·　去重 token 数 '+n(d.unique0[w])+' → '+n(d.unique1[w]);
 el('slotsView').innerHTML=arr(16).map(a=>'<button '+(rows[a]?'':'disabled')+' onclick="displaySlot('+a+')" class="'+(a===j?'on':'')+'"><small>槽 '+a+'</small><br><b>'+(labels[a]<0?'空':('E'+labels[a]))+'</b><br>'+n(rows[a])+' 行</button>').join('');
 const target=16*w+j,e=labels[j],examples=[],by=R.map(()=>0);
 for(let i=0;i<logical.length;i++)if(phys(i)===target){const s=i>>15;by[s]++;if(examples.length<10)examples.push([s,(i>>3)%4096,i%8+1])}
 el('reverse').innerHTML='<h3>E'+e+'　·　原属 R'+(e>>3)+' → R'+w+' 槽 '+j+'　·　物理 ID '+target+'</h3><p>各来源贡献的路由行数</p><div class="chips">'+by.map((v,s)=>'<span>R'+s+'　'+v+'</span>').join('')+'</div><p class="pad">按来源、token 和 Top 顺序列出前 10 条，点击查看完整 Top8</p><div class="chips">'+examples.map(([s,t,k])=>'<button onclick="inspectToken('+s+','+t+')">R'+s+' · '+t+' · Top '+k+'</button>').join('')+'</div>';
}
function bars(id,a,b,start){
 const max=Math.max(...a,...(b||[]));
 el(id).innerHTML=a.map((v,i)=>'<div class="mini"><span>'+(i+start)+'</span><div>'+(b?'<i style="background:#bac9d1;width:'+100*b[i]/max+'%"></i>':'')+'<i style="width:'+100*v/max+'%"></i></div><span>'+(b?n(b[i])+' → ':'')+n(v)+'</span></div>').join('');
}
el('ts').innerHTML=options(32,'来源 R');
el('ti').onchange=el('ts').onchange=trace;
el('worker').innerHTML=options(32,'执行卡 R');
el('worker').value=5;
el('worker').onchange=()=>displaySlot(d.execRows[+el('worker').value].indexOf(Math.max(...d.execRows[+el('worker').value])));
bars('histFan',d.fan1,d.fan0,1);bars('histMove',d.moves,null,0);
displaySlot(8);trace();


function showQ(){
 const e=+el('expert').value,s=+el('source').value,a=d.alloc[e],h=e>>3;
 const quota=i=>d.quota[e*32+i],total=i=>sum(quota(i).map(z=>z[1]));
 el('dest').innerHTML='<p class="pad"><b>E'+e+'　·　原属 R'+h+'　·　全局 '+n(d.v[e])+' 行</b></p><div class="stacked">'+a.map(([j,v],k)=>'<div style="width:'+v*100/d.v[e]+'%;background:'+palette[k]+'">'+(v/d.v[e]>.08?'R'+j:'')+'</div>').join('')+'</div><div class="flex">'+a.map(([j,v,slot],k)=>'<span style="color:'+palette[k]+'"><b>R'+j+'　'+n(v)+' 行</b>　槽 '+slot+' · '+(j===h?'本地':'副本')+'</span>').join('')+'</div>';
 el('qIntro').textContent='来源 R'+s+' 有 '+n(total(s))+' 行选择 E'+e+'。其中 '+quota(s).map(([j,c])=>n(c)+' 行给 R'+j).join('，')+'。';
 let rem=total(s),left=d.v[e],calc=[];
 for(let [j,num] of a){
   let actual=quota(s).find(z=>z[0]===j)[1],exact=rem*num/left;
   calc.push(['R'+j,rem+' × '+n(num)+' / '+n(left),exact.toFixed(2),actual]);
   rem-=actual;left-=num;
 }
 el('quota').innerHTML='<div class="scroll">'+table(['目的','剩余量按比例分配','理论值','整数配额'],calc)+'</div>';
 el('allq').innerHTML=table(['来源','选中行数',...a.map(x=>'给 R'+x[0])],R.map(i=>['<button class="'+(i===s?'on':'')+'" onclick="el(\'source\').value='+i+';showQ()">R'+i+'</button>',n(total(i)),...quota(i).map(x=>x[1])]));
}
el('expert').onchange=el('source').onchange=showQ;
let sel=[6,20];
function peer(){
 const m=el('peer').value,c=m==='off'?d.off:d[m].peers;
 let s='<span></span>'+R.map(i=>'<span>'+i+'</span>').join('');
 for(let i of R){
 s+='<span>'+i+'</span>';
 for(let j of R){
 const a=c[i][j],local=(i>>3)===(j>>3),x=Math.min(1,a/2100);
 let style='background:hsl('+(local?215:174)+',54%,'+(98-x*65)+'%);'+(j%8===0?'border-left:1px solid #657f91;':'')+(i%8===0?'border-top:1px solid #657f91;':'');
 s+='<button title="R'+i+' → R'+j+' · '+n(a)+' 行" data-s="'+i+'" data-d="'+j+'" style="'+style+'" class="'+(sel[0]===i&&sel[1]===j?'sel':'')+'" onclick="sel=['+i+','+j+'];peer()"></button>';
 }}
 el('matrix').innerHTML=s;
 const [i,j]=sel;let peak=0,from,to,cross=0,parts=[];
 for(let u of R)for(let v of R)if((u>>3)!==(v>>3)){cross+=c[u][v];if(c[u][v]>peak){peak=c[u][v];from=u;to=v}}
 el('edge').textContent='来源 R'+i+' → 执行 R'+j+'　·　'+n(c[i][j])+' 行';
 el('edgeStats').innerHTML='<div class="flow"><div><small>全部跨机行数</small><b>'+n(cross)+'</b>'+(100*cross/1048576).toFixed(2)+'%</div><div><small>最忙跨机卡对</small><b>'+n(peak)+' 行</b>R'+from+' → R'+to+'</div></div><p class="note">任意来源卡均有 32,768 行。图上点选任一卡对，查看这两张卡之间的分派。</p>';
 if(m!=='old')for(let e of arr(256)){
 const q=d.quota[e*32+i],v=m==='off'?((e>>3)===j?sum(q.map(x=>x[1])):0):q.find(x=>x[0]===j)?.[1]||0;
 if(v)parts.push([e,v]);
 }
 el('edgeParts').innerHTML=m==='old'?'<p class="sub">原 P50 用于卡对流量对照，切回校准 P50 可查看专家级分解。</p>':table(['专家','原属卡','路由行'],parts.map(([e,v])=>['<button onclick="el(\'source\').value='+i+';expert('+e+')">E'+e+'</button>','R'+(e>>3),n(v)]))+ '<p class="sub">点击专家可查看校准 P50 的 ON 配额。</p>';
}
el('peer').onchange=()=>{const m=el('peer').value;sel=m==='off'?[6,16]:d[m].pair;peer()};
el('sha').textContent=d.sha;el('rawRank').value=16;el('expert').value=145;
drawRank(16);hist();projection();samples();jump(1);showQ();peer();tab(0);
</script></body></html>
'''

if __name__=='__main__':
    main()
