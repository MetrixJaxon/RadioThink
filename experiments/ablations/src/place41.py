"""A bounded, foreground dispatcher for this batch only. Workers run under launch.sh.
It never keeps GPU locks for queued tasks and never stops a process. No scheduling
service, configuration changes, or submitted commands outside this experiment.
"""
from pathlib import Path
import os,sys,time,subprocess,concurrent.futures,socket,json,re
R=Path(__file__).resolve().parents[1]
hosts=['node10','node02','node06','node08','node04']
def check_idle(node):
    # The worker rechecks driver contexts and locks at admission.
    query='nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits'
    cmd=['ssh','-Tn','-o','UserKnownHostsFile=/root/.ssh/known_hosts','-o','StrictHostKeyChecking=yes','-o','BatchMode=yes','-o','ConnectTimeout=5',node,
         'test -f /dev/shm/'+R.name+'/.bundle && '+query]
    try:
        p=subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=9)
        if p.returncode:return []
        data=[tuple(map(int,line.split(','))) for line in p.stdout.decode().strip().splitlines()]
        return [(node,str(i)) for i,m in data if m<=100 and 0<=i<=3]
    except (ValueError,subprocess.TimeoutExpired):return []
def args(k,card):
    if k[:1] in ('E','H','F'):
        assert k[1:] in ('4103','4537')
        seed=int(k[1:]);t='3' if seed==4103 else '4'
        parent='t'+t+'_lora'+str(seed)
        assert (R/'artifacts/roll'/parent/'complete.json').is_file()
        target='t'+t+'_'+dict(E='grpo',H='head',F='pair')[k[0]]+str(seed)
        assert not (R/'weights'/target).exists(),target
        if k.startswith('F'):return ['src/paired41.sh',card,t,str(seed)]
        return ['src/gpu.sh',card,'src/grpo41.py',parent,target,t,'--seed',str(seed+1100),'--epochs','5' if t=='3' else '10']+(['--head'] if k.startswith('H') else [])
    if k.startswith('ref'):
        t=k[-1];assert k in ('ref3','ref4')
        assert (R/('artifacts/eval'+t)/'replication.json').is_file()
        return ['src/reference41.sh',t,card]
    if k.startswith('t'):
        assert re.fullmatch(r't3_(?:smallrf|(?:lora|frozen)(?:4103|4407))|t4_(?:smallrf|(?:lora|frozen)(?:4231|4537))',k)
        t=k[1]
        assert (R/('artifacts/eval'+t)/('new'+t+'_obs.npz')).is_file()
        return ['src/gpu.sh',card,'src/predict41.py',k,t,'--batch','64']
    if k in ('lat3','lat4'):
        assert (R/('config/sealed'+k[-1]+'.json')).is_file()
        return ['src/gpu.sh',card,'tests/timing41.py',k[-1]]
    if k in ('demo_sft','demo_grpo'):
        assert all((R/('config/sealed'+t+'.json')).is_file() for t in ['3','4'])
        return ['src/example41.sh',card,k.split('_')[1]]
    if k=='bundle':
        assert (R/'tests/bundle.json').is_file()
        return ['src/gpu.sh',card,'tests/run_bundle.py','--gpu']
    raise ValueError(k)
def batch(keys):
    assert R==Path.cwd() and R.name.startswith('radiothink_v41_') and socket.gethostname().split('.')[0]=='node04'
    assert len(set(keys))==len(keys)>0
    for k in keys:
        args(k,'0')
        assert not list((R/'control').glob('job_'+k+'_r*')),k
    pending=list(keys);running={};used={};cnt={k:0 for k in keys}
    failed=[]
    limit=time.monotonic()+7200
    print('Requested',pending)
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(hosts)) as pool:
        while pending or running:
            for k,tag in list(running.items()):
                done=R/'control'/tag/'exit'
                if not done.is_file() or not done.stat().st_size:continue
                code=int(done.read_text())
                print('EXIT',k,tag,code,used[k])
                del used[k];del running[k]
                if code in (11,12) and cnt[k]<8:pending.append(k)
                elif code:failed.append(k)
            if pending:
                if time.monotonic()>limit:raise RuntimeError(('timed out',pending))
                avail=[pair for group in pool.map(check_idle,hosts) for pair in group if pair not in used.values()]
                for host,card in avail:
                    if not pending:break
                    k=pending.pop(0);cnt[k]+=1;tag='job_'+k+'_r'+str(cnt[k])
                    call=args(k,card)
                    subprocess.run(['bash','src/launch.sh',host,tag]+call,check=True)
                    used[k]=(host,card);running[k]=tag
                    print('ACQUIRED',k,host,card,tag,call)
            if pending or running:time.sleep(12 if pending else 6)
    if failed:raise RuntimeError(failed)
    print('DONE',keys)
if __name__=='__main__':batch(sys.argv[1:])
