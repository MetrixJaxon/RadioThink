"""One finite study job. Reuse a four-rank communicator across independent fits.
The original fit, rollout, policy and held-out entrypoints provide all numerical work.
"""
import sys,os,time,runpy,json,gc,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
W=ROOT/'weights'
ROLL=ROOT/'artifacts'/'roll'
SEEDS={3:(4103,4407),4:(4231,4537)}
def sha(f):
    with open(f,'rb') as s:return hashlib.file_digest(s,'sha256').hexdigest()
def read(f):return json.loads(Path(f).read_text())
def parse(spec):
    arm,i,j=spec.split(':')
    assert arm in ('no_cyc','no_psd','no_spectra','no_evidence','no_second_rf','feat_psd','feat_cyc','feat_both')
    t=int(j); assert i in ('1','2') and t in SEEDS and (t==4 or arm!='no_second_rf')
    assert i=='2' or arm not in ('no_psd','no_cyc','no_spectra')
    s=SEEDS[t][int(i)-1]
    run=f'ab_{arm}_t{t}_lora{s}'
    return (arm,t,s,run,run.replace('_lora','_grpo'))
def chkrules():
    q=read(ROOT/'config/feature_retrain.json')
    for name,d in q['source_digests'].items():assert d==sha(ROOT/name),name
    a=(ROOT/'src/rollout.py').read_text()
    b=(ROOT/'src/roll_rank.py').read_text()
    assert a.replace("dev=torch.device('cuda:0')","dev=torch.device('cuda',torch.cuda.current_device())")==b and a!=b
def cli(prog,*args):
    import torch
    before=sys.argv
    try:
        sys.argv=[str(ROOT/'src'/prog),*map(str,args)]
        runpy.run_path(sys.argv[0],run_name='__main__')
    finally:
        sys.argv=before
    torch.cuda.synchronize()
    gc.collect()
    torch.cuda.empty_cache()
    print('CLOSED',prog,torch.cuda.current_device(),round(torch.cuda.memory_allocated()/2**20,1),'MiB',flush=True)
    assert torch.cuda.memory_allocated()<1024**3
    torch.cuda.reset_peak_memory_stats()
def fit_roll(specs):
    import torch,torch.distributed as dist
    import sync41
    init,finish=sync41.start,sync41.end
    rank,world,dev=init()
    assert world==4 and torch.cuda.get_device_name(dev).startswith('Tesla V100')
    def team_start():
        assert dist.is_initialized() and dist.get_world_size()==4 and dist.get_rank()==rank
        assert torch.cuda.current_device()==rank
        return rank,world,dev
    def task_end(w):
        assert w==world
        dist.barrier()
    def common_file(p):
        # Let one leader inspect completion before any ranks begin the next step.
        v=torch.tensor([int(p.is_file()) if rank==0 else 0],device=dev)
        dist.broadcast(v,0)
        return bool(v.item())
    sync41.start, sync41.end = team_start,task_end
    try:
        for arm,t,s,run,out in specs:
            os.environ['RT_ABL']=arm
            print('FLOW',rank,arm,t,s,run,flush=True)
            if not common_file(W/run/'done.json'):
                assert not (W/run/'meta.json').exists(),run
                dist.barrier()
                micro,batch,epochs=(16,256,3) if t==3 else (8,128,9)
                cli('fit%d.py'%t,run,'lora','--seed',s,'--micro',micro,'--batch',batch,'--epochs',epochs)
            dist.barrier()
            if not common_file(ROLL/run/'complete.json'):
                cli('roll_rank.py',run,t,'--batch',48 if t==3 else 24,'--rank',rank,'--world',world)
                dist.barrier()
                if rank==0:cli('roll_rank.py',run,t,'--collect')
                dist.barrier()
            if rank==0:
                r=read(ROLL/run/'complete.json')
                assert r['parent_hash']==read(W/run/'done.json')['sha256']
                print('STAGED',run,flush=True)
            dist.barrier()
    finally:
        sync41.start,sync41.end=init,finish
        finish(world)
        gc.collect();torch.cuda.empty_cache()
    return rank
def policy_and_test(spec):
    import torch
    assert not torch.distributed.is_initialized()
    arm,t,s,run,out=spec
    os.environ['RT_ABL']=arm
    os.environ['RT_PILOT']='0'
    assert (W/run/'done.json').is_file() and (ROLL/run/'complete.json').is_file()
    if not (W/out/'done.json').is_file():
        assert not (W/out).exists(),out
        cli('grpo41.py',run,out,t,'--seed',s+1100,'--epochs',5 if t==3 else 10)
    assert read(W/out/'done.json')['parent_hash']==read(W/run/'done.json')['sha256']
    cli('predict_plus.py',t,s,'train',arm,'--batch',64)
    print('SCORABLE',out,flush=True)
def main():
    chkrules()
    mode=sys.argv[1]
    specs=[parse(z) for z in sys.argv[2:]]
    assert 1<=len(specs)<=4 and len(set(specs))==len(specs)
    os.environ['RT_ABL']=specs[0][0]
    if mode=='group':
        r=fit_roll(specs)
        if r<len(specs):policy_and_test(specs[r])
    elif mode=='policy':
        assert int(os.getenv('WORLD_SIZE',1))==1
        for spec in specs:policy_and_test(spec)
    elif mode=='inspect':
        for spec in specs:print(spec)
    else:raise ValueError(mode)
if __name__=='__main__':main()
