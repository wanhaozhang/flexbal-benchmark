"""Parse original device lane spans with the exact source-locked decoder. Standard library only."""
from pathlib import Path
import collections,csv,json,sys,gzip,types,importlib.util,struct,statistics
root=Path(__file__).resolve().parent/'repo'
def module(n,f=None):
    if f:
        spec=importlib.util.spec_from_file_location(n,f)
        m=importlib.util.module_from_spec(spec)
        sys.modules[n]=m
        spec.loader.exec_module(m)
    else:
        m=sys.modules[n]=types.ModuleType(n)
        m.__path__=[]
    if '.' in n:setattr(sys.modules[n.rsplit('.',1)[0]],n.split('.')[-1],m)
    return m
module('deep_ep')
common=module('deep_ep._timer',root/'deep_ep/_timer.py')
p=''
for n in 'deep_ep_experimental.megamoe.timer.bf16'.split('.'):
    p=p+'.'+n if p else n
    module(p)
timer=root/'experiments/megamoe/python/deep_ep_experimental/megamoe/timer/bf16'
prot=module(p+'.protocol',timer/'protocol.py')
parser=module(p+'.trace_parser',timer/'trace_parser.py')
trace=module('exporter',root/'experiments/megamoe/tests/w8a8/merge_rank_traces.py')
def union(spans):
    return sum(b-a for a,b in common.merge_intervals(spans))
def facts(rank,phase,events,origin):
    k=[e for e in events if e['name']=='KERNEL_TIMING']
    assert len({e['core_id'] for e in k})==96
    first=min(e['start_cycle'] for e in k)
    last=max(e['end_cycle'] for e in k)
    spans=collections.defaultdict(lambda:collections.defaultdict(list))
    for e in events:
        a,b=e['start_cycle'],e['end_cycle']
        if b>a:spans[e['name']][e['core_id']].append((a,b))
    row=dict(rank=rank,phase=phase,origin=origin,kernel=(last-first)/1000,
             kernel_start=(first-origin)/1000,lanes=len(k),last_lane=max(k,key=lambda e:e['end_cycle'])['core_id'])
    def stat(name,cores):
        starts=[a for ranges in cores.values() for a,b in ranges]
        ends=[b for ranges in cores.values() for a,b in ranges]
        return dict(rank=rank,phase=phase,stage=name,first_us=(min(starts)-first)/1000,
              last_us=(max(ends)-first)/1000,window_us=(max(ends)-min(starts))/1000,
              max_lane_us=max(union(v) for v in cores.values())/1000,
              sum_lane_us=sum(union(v) for v in cores.values())/1000,
              lanes=len(cores),events=len(starts))
    stats=[stat(n,c) for n,c in spans.items()]
    for engine in ['AIC','AIV']:
        lanes=[e for e in k if e['core_type']==engine]
        row[engine+'_end']=(max(e['end_cycle'] for e in lanes)-first)/1000
        waits=collections.defaultdict(list)
        for n,c in spans.items():
            if n.startswith(engine) and n.endswith('WAIT'):
                for i,v in c.items():waits[i]+=v
        row[engine+'_wait_avg']=sum(union(v) for v in waits.values())/len(lanes)/1000
    for name in ('AIC_GMM2','AIC_BW_DX','AIC_BW_DW2','AIC_BW_DW1','AIV_BW_DP_REDUCE','AIV_BW_OWNER_DW1_SUM','AIV_BW_OWNER_DW2_SUM','AIV_BW_COMBINE_PUT','AIV_FINAL_CROSS_RANK_WAIT','AIV_UNPERMUTE','AIV_REPLICA_W1','AIV_REPLICA_W2'):
        if name in spans:
            s=stat(name,spans[name])
            for f in ('first_us','last_us','max_lane_us'): row[name+'_'+f]=s[f]
    return row,stats
def writecsv(path,rows):
    with path.open('w',newline='') as stream:
        w=csv.DictWriter(stream,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader();w.writerows(rows)
def run(d):
    d=Path(d); info=json.loads((d/'job.json').read_bytes())
    assert info['ep']==32
    data=d/'timer'
    allstats=[]; allrows=[]
    for phase in ('forward','backward'):
        origins={}
        with gzip.open(d/(phase+'.json.gz'),'wt',compresslevel=2,encoding='utf8') as f:
            f.write('{"displayTimeUnit":"ns","traceEvents":[')
            for rank in range(32):
                events,header=parser.decode(data/f'rank_{rank}_{phase}_time.bin',rank)
                assert header['phase']==phase and header['lanes']==96
                kernel=min(e['start_cycle'] for e in events if e['name']=='KERNEL_TIMING')
                lanes=[]
                if phase=='forward' and (plan:=data/f'rank_{rank}_planner_time.bin').is_file():
                    marks=prot.RANK_PLANNER_MARKS
                    lanes=list(struct.iter_unpack('<'+'Q'*len(marks),plan.read_bytes()))
                    assert len(lanes)==32 and all(l[0]>0 and list(l)==sorted(l) for l in lanes)
                origin=min([kernel]+[l[0] for l in lanes])
                origins[rank]=dict(origin=origin,kernel=kernel)
                row,stats=facts(rank,phase,events,origin)
                if lanes:
                    row['planner']=(max(l[-1] for l in lanes)-origin)/1000
                    row['handoff']=row['kernel_start']-row['planner']
                allrows.append(row);allstats.extend(stats)
                if rank:f.write(',')
                f.write(','.join(json.dumps(e,ensure_ascii=False) for e in trace.layout(rank,phase)))
                for lane,times in enumerate(lanes):
                    for name,a,b in zip(marks[1:],times,times[1:]):
                        if b>a:
                            f.write(','+json.dumps(dict(name=name,ph='X',cat='planner',pid=rank,tid=trace.track(rank,lane,1),ts=(a-origin)/1000,dur=(b-a)/1000)))
                for e in events:
                    if e['end_cycle']<=e['start_cycle']:continue
                    name=e['name']
                    args=dict(e['task'],start_cycle=e['start_cycle'],end_cycle=e['end_cycle'],core=e['core_id'],slot=e['slot'],wave=e.get('wave_id'))
                    rec=dict(name=name,ph='X',cat='wait' if name.endswith('WAIT') else 'raw',pid=rank,tid=e['core_id']+1,
                             ts=(e['start_cycle']-origin)/1000,dur=(e['end_cycle']-e['start_cycle'])/1000,args=args)
                    f.write(','+json.dumps(rec,separators=(',',':')))
                if rank%8==7:print(phase,rank,flush=True)
            f.write('],"otherData":'+json.dumps(dict(origins=origins,clock='Rank-local origin per phase. Raw overlapping intervals. Planner marks mapped to AIV0.'))+'}')
        writecsv(d/'trace_stages.csv',allstats);writecsv(d/'trace_ranks.csv',allrows)
    print('All 64 traces decoded')
if __name__=='__main__':run(sys.argv[1])
