"""One finite batch. Attach eight in-flight training processes and run only the six specified successors."""
import fcntl,json,sys,os,time,subprocess as sp,datetime as dt,traceback
from pathlib import Path
R=Path(__file__).resolve().parents[1]
os.chdir(R)
Q=R/'finish'
S=Q/'queue.json'
Q.mkdir(exist_ok=True)
def utc():return dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds')
def save(data):
    w=S.with_suffix('.tmp')
    w.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
    w.replace(S)
def log(s):print(utc(),s,flush=True)
def child(argv,timeout=50):
    return sp.run(argv,stdout=sp.PIPE,stderr=sp.STDOUT,text=True,timeout=timeout)
pool=['02','10','03','04']
ssh='ssh -T -n -o UserKnownHostsFile=/root/.ssh/known_hosts -o StrictHostKeyChecking=yes -o BatchMode=yes -o ConnectTimeout=8'.split()
def ready(n):
    # Observe all four V100s. The launch script repeats admission and locks each GPU.
    cmd='test -f /dev/shm/'+R.name+'/.bundle && nvidia-smi --query-gpu=name,memory.used --format=csv,noheader,nounits'
    try:
        p=child(ssh+['node'+n,cmd],20) if n!='04' else child(['bash','-c',cmd],20)
        a=p.stdout.strip().splitlines()
        return p.returncode==0 and len(a)==4 and all(x.startswith('Tesla V100-PCIE-32GB') and int(x.rsplit(',',1)[1])<=450 for x in a)
    except (sp.TimeoutExpired,ValueError,OSError):return False
live=["flow_spec2_psd1","flow_ev1_cyc1","al1_time03e","al1_rf03e","al2_bothbranches9","al2_feat_cyc9","al2_feat_psd9","flow_both1_ev2"]
jobs={k:dict(name=k,tag=k,kind='live',status='running',attempt=0,dep=[],node='') for k in live}
def add(name,kind,node,cmd,dep):
    jobs[name]=dict(name=name,tag='',node=node,kind=kind,cmd=cmd,dep=dep,status='pending',attempt=0)
add('flow_psd2_cyc2','four','','study_flow.sh four feat_psd:2:3 feat_psd:2:4 feat_cyc:2:3 feat_cyc:2:4',[])
add('flow_both2_rf2','four','','study_flow.sh four feat_both:2:3 feat_both:2:4 no_second_rf:2:4',[])
add('al2_feat_both9','single','09','align9n.sh 0 2 feat_both',['al2_bothbranches9'])
add('al2_time9','single','09','align9n.sh 3 2 no_time',['al2_feat_cyc9'])
add('al2_rf9','single','09','align9n.sh 2 2 no_rf',['al2_feat_psd9'])
add('phase2_9','single','09','phase9.sh 0 full drop_phase drop_envelope drop_both',['al2_feat_both9'])
def ctrl(j,k):
    p=R/'control'/j['tag']/k
    try:return p.read_text().strip()
    except FileNotFoundError:return ''
def record(j,status,**kwargs):
    if status!=j['status']:log(f"{j['name']}: {status} {kwargs}")
    j.update(status=status,changed=utc(),**kwargs)
def poll(j):
    if j['status']!='running':return
    n=ctrl(j,'node').removeprefix('node')
    if n:j['node']=n
    x=ctrl(j,'exit')
    if not x:
        if not n and time.time()-j.get('since',time.time())>240:
            # A failed login before remote mkdir leaves no state. Confirm this on the owner.
            try:
                result=child(ssh+['node'+j['node'],'cd '+str(R)+' && test ! -d control/'+j['tag']],20)
                if result.returncode==0:record(j,'pending',reason='unsubmitted')
            except Exception:pass
        return
    if x=='0':record(j,'complete',code=0);return
    if j['kind']!='live' and x in ('11','12'):
        record(j,'pending',code=int(x),reason='busy',after=time.time()+100);return
    if j['kind']=='single' and j['attempt']<3:
        record(j,'pending',code=int(x),reason='retry recoverable alignment or probe',after=time.time()+120);return
    record(j,'failed',code=int(x),log='logs/'+j['tag']+'.log')
def launch(j,node):
    tag='fq_'+j['name']+'_'+str(j['attempt']+1)
    # Record intent first, so a restarted controller reattaches instead of duplicating work.
    record(j,'running',node=node,tag=tag,attempt=j['attempt']+1,since=time.time())
    save(state)
    command=['bash','src/launch3.sh' if node=='03' else 'src/launch.sh','node'+node,tag,'src/'+j['cmd'].split()[0],*j['cmd'].split()[1:]]
    try:
        p=child(command,65);log(p.stdout.strip()[-500:])
    except Exception as e:log(str(e))
def tick():
    for j in jobs.values():poll(j)
    held={j['node'] for j in jobs.values() if j['status']=='running' and j['node'] in pool}
    for j in jobs.values():
        if j['status']!='pending' or j.get('after',0)>time.time():continue
        parents=[jobs[k]['status'] for k in j['dep']]
        if any(k in ('failed','blocked') for k in parents):record(j,'blocked');continue
        if not all(k=='complete' for k in parents):continue
        if j['kind']=='single':launch(j,'09');continue
        for n in pool:
            if n not in held and ready(n):
                launch(j,n);held.add(n);break
    state.update(checked=utc(),counts={k:sum(j['status']==k for j in jobs.values()) for k in ['complete','running','pending','failed','blocked']})
    save(state)
def check_plan():
    assert len(jobs)==14 and len(live)==8
    for k,j in jobs.items():
        if j['kind']=='live':
            assert (R/'control'/k/'pid').exists(),k
            continue
        assert set(j['dep']).issubset(jobs)
        a=j['cmd'].split()
        assert (R/'src'/a[0]).exists()
        if j['kind']=='single':assert a[1] in ['0','2','3']
        else:assert a[0]=='study_flow.sh' and 3<=len(a[2:])<=4
    print('plan checked',len(live),'active +',len(jobs)-len(live),'successors',flush=True)
if __name__=='__main__':
    check_plan()
    if '--check' in sys.argv:sys.exit(0)
    lock=(Q/'queue.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    state=dict(start=utc(),phase='training',jobs=jobs)
    if S.is_file():
        state=json.loads(S.read_text());assert set(state['jobs'])==set(jobs)
        if state['phase']=='complete':sys.exit(0)
        jobs=state['jobs']
    try:
        while True:
            tick()
            if not any(j['status'] in ('pending','running') for j in jobs.values()):break
            time.sleep(50)
        if not all(j['status']=='complete' for j in jobs.values()):raise RuntimeError('Inspect failed jobs in queue.json')
        state['phase']='scoring';save(state)
        # Allow for shared-directory metadata propagation before checking all file digests.
        time.sleep(90)
        with (Q/'scoring.log').open('a') as out:
            sp.run(['bash','src/finish_score.sh'],check=True,stderr=sp.STDOUT,stdout=out)
        state.update(phase='complete',end=utc());save(state)
        log('All tasks and scoring complete')
    except BaseException as exc:
        state.update(phase='failed',error=str(exc),end=utc());save(state)
        traceback.print_exc();raise
