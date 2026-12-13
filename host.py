"""One short, foreground EP32 job per host. Python 3.6+."""
import subprocess as sp, sys, os, re, json, time, select, signal
from pathlib import Path

def cmd(*args):
    return sp.check_output(args,timeout=12,universal_newlines=True).strip()

def driver_holders(text):
    blocks=re.split(r'(?m)^udevid (?=\d+ )',text)[1:]
    by_id={b.split()[0]:b for b in blocks}
    if not set('01234567').issubset(by_id):
        raise RuntimeError('Incomplete /proc/uda/udevice inventory')
    return [i for i in '01234567' if re.search(r'has used by container|shared dev used by ns id',by_id[i])]

def snapshot(before=True):
    raw=cmd('npu-smi','info')
    ok=re.findall(r'^\|\s*([0-7])\s*\|\s*Ascend950DT\s*\|\s*OK\s*\|',raw,re.M)
    idle=re.findall(r'No running processes found in NPU ([0-7])',raw)
    processes=re.findall(r'^\|\s*([0-7])\s*\|\s*(\d+)\s*\|',raw,re.M)
    result=dict(ok=sorted(set(ok)),idle=sorted(set(idle)),pids=[int(p) for _,p in processes])
    if before:
        path=Path('/proc/uda/udevice')
        raw=path.read_text() if os.access(str(path),os.R_OK) else cmd('sudo','-n','cat',str(path))
        result['reserved']=driver_holders(raw)
    return result
def free(s):
    return s['ok']==s['idle']==list('01234567') and not s['pids'] and s.get('reserved')==[]
def stop_own(name,token):
    found=sp.run(['docker','inspect','--format','{{.Id}} {{index .Config.Labels "ep32.job"}}',name],
                 stdout=sp.PIPE,stderr=sp.DEVNULL,universal_newlines=True,timeout=10)
    parts=found.stdout.split()
    if len(parts)==2 and parts[1]==token and re.fullmatch('[a-f0-9]{64}',parts[0]):
        sp.run(['docker','rm','-f',parts[0]],timeout=15,check=True)
def control(timeout):
    if select.select([sys.stdin],[],[],timeout)[0]:
        line=sys.stdin.readline().strip()
        if line in ('go','pulse'):return line
        raise RuntimeError('Coordinator cancelled or disconnected')
def launch(a):
    node=a['node']
    if node not in (1,2,3,5,6,7,8) or any(n not in (1,2,3,5,6,7,8) for n in a['nodes']):
        raise RuntimeError('Node outside the eligible list')
    t=a['release']
    folder=a['folder']
    rank=a['nodes'].index(node)
    token=a['token']
    name='whz-ep32-'+token+'-'+str(node)
    if a['task']=='stop':
        stop_own(name,token)
        return
    assert cmd('docker','image','inspect',a['image'],'--format','{{.Id}}')==a['image']
    ip=a['data_host'].format(node=node)
    assert ip+'/' in cmd('ip','-4','-brief','a','show','dev',a['iface'])
    args=['docker','run','--rm','--name',name,'--label','ep32.job='+token,'--log-driver','none',
          '--user',str(os.getuid())+':'+str(os.getgid()),'--group-add','1000','--group-add',a['share_gid'],
          '--tmpfs','/tmp:rw,exec,size=16g','-v',t+':/job:ro','-v',folder+':/runbench:ro','-v',folder+'/out:/out',
          '-v','/usr/local/Ascend/driver:/usr/local/Ascend/driver:ro','-e','HOME=/tmp',
          '-v',folder+'/passwd'+str(node)+':/etc/passwd:ro','-v',folder+'/group'+str(node)+':/etc/group:ro',
          '--entrypoint','/usr/bin/timeout']
    if a['task']=='probe':
        sp.run(args+['--network','none','--cap-drop','ALL',a['image'],'-k','5','95','bash','/runbench/launch.sh','probe'],check=True,timeout=110)
        return
    if a['task']!='run':raise ValueError('task')
    if not free(snapshot()):raise RuntimeError('busy before rendezvous')
    print('READY',flush=True)
    if control(45)!='go' or not free(snapshot()):raise RuntimeError('late conflict or missed release')
    args+=['--privileged','--network','host','--ipc','host','-v','/dev:/dev',
           '-v','/usr/local/dcmi:/usr/local/dcmi:ro','-v','/etc/hccn.conf:/etc/hccn.conf:ro',
           '-e','MASTER_ADDR='+a['data_host'].format(node=a['nodes'][0]),'-e','MASTER_PORT='+str(a['port']),
           '-e','HCCL_IF_IP='+ip,'-e','NODE_RANK='+str(rank),'-e','NNODES='+str(len(a['nodes'])),
           a['image'],'-k','8','600','bash','/runbench/launch.sh',a['case'],a['mode'],str(a['cap'])]
    def interrupted(*_):raise RuntimeError('disconnected')
    for sig in (signal.SIGTERM,signal.SIGHUP,signal.SIGINT):signal.signal(sig,interrupted)
    p=None
    try:
        p=sp.Popen(args,stdin=sp.DEVNULL)
        start=last=time.monotonic()
        while p.poll() is None:
            if control(2.5)=='pulse':last=time.monotonic()
            if time.monotonic()-last>22 or time.monotonic()-start>625:raise TimeoutError('watchdog')
            state=snapshot(before=False)  # The running container itself now owns the devices.
            if len(state['ok'])!=8:raise RuntimeError('health changed')
            if state['pids'] and p.poll() is None:
                cid=cmd('docker','inspect','--format','{{.Id}}',name)
                if not re.fullmatch('[a-f0-9]{64}',cid):raise RuntimeError('container id unknown')
                for pid in state['pids']:
                    try:
                        if cid not in Path('/proc/'+str(pid)+'/cgroup').read_text():
                            raise RuntimeError('External NPU user, yielding immediately')
                    except (FileNotFoundError,ProcessLookupError):
                        continue
        if p.returncode:raise RuntimeError('job exited '+str(p.returncode))
    finally:
        stop_own(name,token)
        if p and p.poll() is None:p.wait(timeout=15)
    print('RELEASED',flush=True)
if __name__=='__main__':
    if len(sys.argv)==1:
        print(json.dumps(dict(snapshot(),uid=os.getuid(),gid=os.getgid())))
    else:launch(json.loads(sys.argv[1]))
