import os,sys,json,hashlib
from pathlib import Path
import numpy as np
from driver_adapter import adapted_source
root=Path(__file__).resolve().parent
kind='timer' if (root/'timer.enabled').is_file() else 'perf'
repo=Path('/job/source-'+kind)
sys.path.append(str(repo))
def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def validate():
    lock=json.loads((root/'source_lock.json').read_text())
    # The no-device CANN runtime may print diagnostic lines after Python exits.
    proof,=[json.loads(line) for line in Path(f'/job/wheels/{kind}/native-proof.json').read_text().splitlines() if line.startswith('{"commit"')]
    wheel,=Path(f'/job/wheels/{kind}').glob('*.whl')
    if len(proof['native_payload'])!=3 or sha(wheel)!=proof['wheel_sha256']:raise RuntimeError('incomplete wheel proof')
    if lock['commit']!=proof['commit'] or lock['candidate']['source_tree']!=proof['tree']:
        raise RuntimeError('wheel provenance mismatch')
    for p,digest in proof['native_payload'].items():
        if sha(Path('/job/installed')/kind/p)!=digest:raise RuntimeError('wrong native payload: '+p)
    for f,h in lock['inputs'].items():
        if sha(root/f)!=h: raise RuntimeError('input checksum failed '+f)
    arr=np.load(root/lock['route'],allow_pickle=False)
    ep=8*len(lock['candidate']['nodes'])
    nf=json.loads((root/'job.json').read_text())['frames']
    assert ep==32 and arr.shape==((32,4096,8) if nf==1 else (nf,32,4096,8))
    assert arr.dtype==np.int32 and 0<=arr.min()<=arr.max()<256
    assert np.all(np.diff(np.sort(arr,axis=-1),axis=-1)>0)
    with np.load(root/lock['meta'],allow_pickle=False) as m:
        for i,ids in enumerate(arr.reshape(-1,32,4096,8)):
            c=np.stack([np.bincount(z.ravel(),minlength=256) for z in ids])
            assert np.array_equal(c,m['source_counts'].reshape(nf,32,256)[i])
            assert np.array_equal(c.sum(0),m['global_counts'].reshape(nf,256)[i])
            assert c.sum(0).reshape(ep,8).sum(1).max()<=lock['capacity']
    path,source=adapted_source(repo)
    compile(source,str(path),'exec')
    if os.environ.get('RANK')=='0' and sys.argv[1:]!=['--probe']:
        Path('/out/runtime.json').write_text(json.dumps(proof))
    print(f'EP{ep}_PROBE_OK',lock['commit'],lock['route'],flush=True)
if __name__=='__main__':
    if sys.argv[1:] == ['--probe']:
        validate()
        import torch,torch_npu,deep_ep
        from deep_ep_experimental.megamoe import _C
        assert bool(_C.timer_enabled)==(kind=='timer') and deep_ep.__file__.startswith(f'/job/installed/{kind}/')
        print('NATIVE_LOAD_OK',flush=True)
    else:
        ep=len(json.loads((root/'source_lock.json').read_text())['candidate']['nodes'])*8
        if ep not in (16,32) or (os.environ['WORLD_SIZE'],os.environ['LOCAL_WORLD_SIZE'])!=(str(ep),'8'):raise ValueError('world size mismatch')
        validate()
        import torch_npu
        path,source=adapted_source(repo)
        exec(compile(source,str(path),'exec'),{'__name__':'__main__','__file__':str(path)})
