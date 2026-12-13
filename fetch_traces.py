"""Download only a validated job's device timer buffers, losslessly compressed for transport."""
from run import *
import re,os
from pathlib import Path
out=(HERE/'results'/sys.argv[1]).resolve()
assert out.parent==HERE/'results' and re.fullmatch('[A-Za-z0-9_-]+',out.name)
a=json.loads((out/'job.json').read_bytes())
assert a['timer'] and a['folder']==ROOT+'/jobs/'+out.name
assert json.loads((out/'summary.json').read_bytes())['exact']
d=out/'timer'
d.mkdir(exist_ok=True)
cmd='set -eo pipefail;cd '+a['folder']+'/out;tar cf - timer/rank_*_time.bin timer/rank_*_capture.json | gzip -1'
save=out/'raw_timer.tar.gz'
if not save.exists():
    with save.with_suffix('.part').open('wb') as f:run(1,cmd,stdout=f,timeout=540)
    save.with_suffix('.part').replace(save)
print('downloaded',save,save.stat().st_size,flush=True)
with tarfile.open(save,'r|gz') as tar:
    for member in tar:
        if not member.isfile() or not re.fullmatch('timer/rank_[0-9]+_(?:(?:forward|backward|planner)_time.bin|capture.json)',member.name):raise ValueError(member.name)
        tar.extract(member,out,filter='data')
for i in range(32):
    m=json.loads((d/f'rank_{i}_capture.json').read_bytes())
    assert m['rank']==i and m['world_size']==32 and m['phases']==['forward','backward']
    if i==0:libs=m['libraries']
    assert m['libraries']==libs
    for p in ['forward','backward']:assert (d/f'rank_{i}_{p}_time.bin').stat().st_size>0
print('32 capture manifests OK',flush=True)
sp.run([sys.executable,'-B','trace_review.py',str(out)],cwd=HERE,check=True)
