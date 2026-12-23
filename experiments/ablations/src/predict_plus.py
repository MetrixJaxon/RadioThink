"""Held-out observation replay under explicit interventions. This program never reads labels."""
from predict41 import read_obs,apply
from ledger41 import *
from roll_core import *
import argparse,intervention
from q4 import K,J
from time import perf_counter
def load(p):return json.loads(p.read_text())
def score_only(d):
    return {k:float(d[k]) for k in ('threshold','stream_th','score') if k in d}
def reward_modes(t):
    return ['no_cost','no_kl','free','g2']+(['no_stream'] if t==3 else ['rho64','rho1024'])
def names(t,seed,kind,a):
    prefix=f'ab_{a}_' if kind=='train' else ''
    if kind=='train' and a=='no_psd' and seed in (4103,4231) and os.getenv('RT_PILOT','0')!='1':prefix='ab4_no_psd_'
    sft=f'{prefix}t{t}_lora{seed}'
    policy={'grpo':sft.replace('_lora','_grpo')}
    if kind=='reward':
        policy.update({k:f'ab_{k}_t{t}_grpo{seed}' for k in reward_modes(t)})
    return sft,policy
@torch.no_grad()
def verify(net,d,t,dev):
    # Feature and token masks must have the intended coverage even for a second view.
    x=torch.as_tensor(d['iq'][:5],device=dev)
    report={}
    for mask in ['full','no_psd','no_cyc','no_spectra','no_time','no_rf','feat_psd','feat_cyc','feat_both','full']:
        os.environ['RT_ABL']=mask
        curr=net.rfnet.rf(x)
        if mask=='full' and not report:
            ref=curr
            report['full_shape']=list(curr.shape)
            continue
        diff=(curr-ref).float().abs().amax((0,2))
        if mask=='full':assert torch.equal(curr,ref)
        if mask in intervention.RANGES:
            i,j=intervention.RANGES[mask]
            assert torch.count_nonzero(curr[:,i:j])==0
            assert torch.all(diff[i:j]>0) and torch.all(diff[:i]==0) and torch.all(diff[j:]==0)
        if mask in intervention.FEATURES:
            assert torch.all(diff[:65]==0) and torch.all(diff[73:]>0)
            if mask=='feat_cyc':assert torch.all(diff[65:73]==0)
            else:assert torch.all(diff[65:73]>0)
        report[mask]=[float(diff[i:j].max()) for i,j in [(0,65),(65,73),(73,81)]]
    z=torch.as_tensor(d['z'][:5,0] if t==3 else d['z0'][:5],device=dev)
    idx=torch.arange(len(z),device=dev)%2
    u=net.tokens(z,idx)
    for mask in ['no_evidence','no_initial_evidence','no_second_evidence']:
        os.environ['RT_ABL']=mask
        v=net.tokens(z,idx)
        assert torch.equal(u[:,-1],v[:,-1])
        off=(idx>=0 if mask=='no_evidence' else idx==0 if mask=='no_initial_evidence' else idx==1)
        assert torch.count_nonzero(v[off,:-1])==0 and torch.equal(u[~off],v[~off])
        report[mask]=int(off.sum())
    os.environ['RT_ABL']='full'
    return report
def go(args):
    dev=torch.device('cuda')
    t=args.task;kind=args.kind;seed=args.seed
    assert seed in seeds(t)
    tags=E3 if t==3 else E4
    if args.panels!='all':tags=args.panels.split(',')
    assert set(tags)<=set(E3 if t==3 else E4)
    a=args.arm
    if kind=='train':assert a in intervention.VALID
    run,npol=names(t,seed,kind,a)
    out=R/'result'/kind/('t%d_%d'%(t,seed))
    out.mkdir(exist_ok=True,parents=True)
    init_seed(seed)
    t0=perf_counter()
    parent=load(W/run/'done.json')['sha256']
    for k,w in npol.items():assert load(W/w/'done.json')['parent_hash']==parent
    net,fit=get_sft(run,t,dev)
    pol={k:get_policy(w,net,t,dev) for k,w in npol.items()}
    print('loaded',run,npol,round(perf_counter()-t0,1))
    thresholds={k:score_only(th) for k,(_,th) in pol.items()}
    thresholds['sft']=score_only(fit)
    if kind=='mask':
        arms=['full','feat_psd','feat_cyc','feat_both','no_psd','no_cyc','no_spectra','no_time','no_rf','no_evidence','no_initial_evidence','no_second_evidence']
        if t==4:arms.insert(7,'no_second_rf')
        if args.only:arms=args.only.split(',')
        if not args.skip_test:
            obs=read_obs(t,'b210')[1]
            test=verify(net,obs,t,dev)
            print('MASK_CHECK',test)
            dump(out/'checks.json',test)
    elif kind=='reward':arms=['full']
    else:arms=[a]
    meta=dict(task=t,seed=seed,run=run,run_hash=parent,kind=kind,thresholds=thresholds,
              policies={k:dict(run=w,sha256=load(W/w/'done.json')['sha256']) for k,w in npol.items()})
    # Each tag can be finalized independently. Raw arrays contain no target, group or metric.
    for tag in tags:
        _,d=read_obs(t,tag)
        print('panel',tag,len(d['iq']),flush=True)
        for mask in arms:
            os.environ['RT_ABL']=mask
            assert intervention.arm()==mask
            keyname='aux_no_psd' if kind=='train' and mask=='no_psd' and seed in (4103,4231) and os.getenv('RT_PILOT','0')=='1' else mask
            key=keyname+'_'+tag
            dest=out/(key+'.npz');receipt=out/(key+'.json')
            if receipt.is_file():
                rec=load(receipt);assert rec['sha256']==sha(dest) and rec['run_hash']==parent and rec['thresholds']==thresholds
                continue
            step=perf_counter()
            y=apply(net,pol,t,d,args.batch,dev)
            assert all(len(v)==len(d['iq']) and np.isfinite(v).all() for v in y.values())
            save(dest,**y)
            receipt_data=dict(**meta,mask=keyname,position_mask=mask,panel=tag,n=len(d['iq']),batch=args.batch,sha256=sha(dest),seconds=perf_counter()-step)
            dump(receipt,receipt_data)
            print('SAVED',kind,t,seed,tag,mask,round(perf_counter()-step,2),int(torch.cuda.max_memory_allocated()/2**20),flush=True)
    print('FINISHED',kind,t,seed,round(perf_counter()-t0,1))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('task',type=int,choices=[3,4]);p.add_argument('seed',type=int)
    p.add_argument('kind',choices=['train','mask','reward']);p.add_argument('arm',nargs='?',default='full')
    p.add_argument('--batch',type=int,default=48);p.add_argument('--panels',default='all')
    p.add_argument('--only');p.add_argument('--skip-test',action='store_true')
    go(p.parse_args())
