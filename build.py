"""Build a source-locked wheel in the lab CPU-only image."""
import hashlib,subprocess as sp,shlex,sys,os,uuid
from pathlib import Path
HERE=Path(__file__).resolve().parent
REPO=HERE/'repo'
import json, re
config=HERE/'lab.local.json'
lab=json.loads((config if config.exists() else HERE/'lab.example.json').read_text(encoding='utf-8-sig'))
USER,GROUP,IFACE=lab['user'],str(lab['group']),lab['interface']
ROOT,CACHE,BASE,REF,IMAGE=(lab[k] for k in ('ROOT','CACHE','BASE','REF','IMAGE'))
def check_lab():
    if not config.exists():raise SystemExit('Set up lab.local.json before contacting a host')
    for v in (ROOT,CACHE,BASE,REF):
        if not re.fullmatch(r'/[A-Za-z0-9_./-]+',v) or '..' in v.split('/'):raise ValueError('Invalid lab path')
    if not re.fullmatch(r'[A-Za-z0-9_.-]+',IFACE) or not re.fullmatch(r'[a-zA-Z_][a-zA-Z0-9_-]*',USER):raise ValueError('Invalid account or interface')
    if not GROUP.isdigit() or not re.fullmatch(r'sha256:[a-f0-9]{64}',IMAGE):raise ValueError('Invalid GID or image')
    for field in ('ssh_host','data_host'):
        if '{node}' not in lab[field] or not re.fullmatch(r'[A-Za-z0-9.-]+',lab[field].format(node=1)):raise ValueError(field)
def ssh(n):
    check_lab()
    return ['ssh','-T','-o','BatchMode=yes','-o','ConnectTimeout=10','-o','ServerAliveInterval=12','-o','KexAlgorithms=curve25519-sha256',USER+'@'+lab['ssh_host'].format(node=n)]
def git(*args):
    return sp.check_output(['git',*args],cwd=REPO).decode().strip()
def run(n,cmd,**kw):
    return sp.run(ssh(n)+[cmd],check=True,**kw)
def snapshot():
    """Read the working copy through a private index. Never change HEAD or the user's staging area."""
    if git('ls-files','-u'):
        raise RuntimeError('Resolve the outstanding Git merge before measuring')
    head=git('rev-parse','HEAD')
    untracked=git('ls-files','--others','--exclude-standard','--','experiments/megamoe','csrc','deep_ep')
    if untracked:
        raise RuntimeError('New source files must be git-added first:\n'+untracked)
    if not git('status','--porcelain','-uno'):return head,'HEAD'
    import tempfile,shutil
    with tempfile.TemporaryDirectory(dir=HERE) as d:
        tmpidx=Path(d)/'index'
        shutil.copyfile(REPO/'.git/index',tmpidx)
        env=dict(os.environ,GIT_INDEX_FILE=str(tmpidx))
        sp.run(['git','add','-u'],cwd=REPO,env=env,check=True)
        tree=sp.check_output(['git','write-tree'],cwd=REPO,env=env).decode().strip()
    if tree==git('rev-parse',head+'^{tree}'):return head,'HEAD'
    ref='refs/benchmarks/'+head+'-'+tree
    prev=git('for-each-ref','--format=%(objectname)',ref)
    if not prev:
        prev=git('commit-tree',tree,'-p',head,'-m','EP32 benchmark snapshot of tracked working files')
        git('update-ref',ref,prev,'0'*40)
    return prev,ref

def build(n=1,kind='perf'):
    assert kind in ('perf','timer')
    head,ref=snapshot()
    tree=git('rev-parse',head+'^{tree}')
    cached=CACHE+'/'+head+'-'+kind
    # Read-only reuse only when the release matches exactly. All new builds go to V2.
    if head in ('6cbf520029e5b89ca2a09281178bb6ca3ca71b12',
                '1ed1355c85bf2b015b336ca80ee14458c4a524cf'):
        existing=sp.run(ssh(n)+[f'cd {cached} && test -s wheels/{kind}/native-proof.json && test -f ready && sha256sum -c wheels/{kind}/SHA256SUMS'],stdout=sp.DEVNULL)
        if existing.returncode==0:
            print('Verified read-only release',cached,flush=True)
            return cached
    dst=ROOT+'/'+head+'-'+kind
    print('Release',dst,flush=True)
    check=sp.run(ssh(n)+[f'if test ! -d {dst}; then exit 44; fi; cd {dst} && test -f ready && test -s wheels/{kind}/native-proof.json && sha256sum -c wheels/{kind}/SHA256SUMS'])
    if check.returncode==0:
        return dst
    if check.returncode!=44:raise RuntimeError('SSH or existing release check failed')
    ident=uuid.uuid4().hex[:10]
    t=dst+'.build-'+ident
    bundle=HERE/(ident+'.bundle')
    git('bundle','create',str(bundle),ref)
    if git('bundle','list-heads',str(bundle)).split()[0]!=head:
        raise RuntimeError('Source changed during packaging')
    data=bundle.read_bytes()
    sha=hashlib.sha256(data).hexdigest()
    run(n,f"""set -e
umask 0002
mkdir -p {ROOT}
mkdir {t}
cd {t}
cat > source.bundle
echo '{sha}  source.bundle' | sha256sum -c -
git init -q source-{kind}
git -C source-{kind} fetch -q "$PWD/source.bundle" {ref}
git -C source-{kind} checkout -q --detach {head}
test "$(git -C source-{kind} rev-parse HEAD)" = {head}
mkdir build
cp {BASE}/build/precompile-native.py build/
sed -e 's/^commit=.*/commit={head}/' -e 's/^tree=.*/tree={tree}/' {BASE}/build/candidate.sh > build/candidate.sh
grep ' /reference/' {BASE}/build-dependencies.sha256 > build-dependencies.sha256
echo '{sha}  /job/source.bundle' >> build-dependencies.sha256
echo "root:x:0:0:root:/root:/bin/bash" > passwd
echo "{USER}:x:$(id -u):$(id -g):NPU runner:/tmp:/bin/bash" >> passwd
printf "root:x:0:\\nHwHiAiUser:x:1000:{USER}\\n{USER}:x:$(id -g):\\nshare:x:{GROUP}:{USER}\\n" > group
echo "CPU build: $PWD"
docker run --rm --network none --cap-drop ALL --user $(id -u):$(id -g) --group-add {GROUP} --group-add 1000 --cpus=8 --tmpfs /tmp:rw,exec,size=16g -v $PWD:/job -v $PWD/passwd:/etc/passwd:ro -v $PWD/group:/etc/group:ro -e HOME=/tmp -v {REF}:/reference:ro -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro --entrypoint /usr/bin/timeout {IMAGE} -k 8 4200 bash /job/build/candidate.sh {kind} > build.log 2>&1 || {{ tail -45 build.log; exit 1; }}
test -s wheels/{kind}/native-proof.json
sha256sum -c wheels/{kind}/SHA256SUMS
touch ready
cd ..
mv -T {t} {dst}
""",input=data)
    return dst
if __name__=='__main__': build(int(sys.argv[1]) if len(sys.argv)>1 else 1)
