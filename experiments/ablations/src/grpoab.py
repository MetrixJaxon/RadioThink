"""GRPO on the choice of observation, with fixed downstream SFT predictions.
This is a contextual, one-action problem. A frozen rollout table is the exact
environment for that decision. Actions are resampled from the current policy.
A separate FFN adapter for the decision token keeps the numerical estimates
unchanged, and makes intentionally spoiling an initial estimate impossible.
"""
from roll_core import *
from sync41 import atomic_pt,lr_set,reduce_grads
from q4 import raw4,decisions4
from t4phy41 import recover,rho
from defs41 import *
import argparse,gc
mode=os.environ.get('RT_REWARD','std')
assert mode in ('std','no_cost','free','no_kl','rho64','rho1024','g2','no_stream')

def utility4(flat,x,ref,cand):
    raw=raw4(flat)
    result=[];cost=[]
    # Replay the *actual* SFT bandwidth and selected carrier in each view.
    for p in [1e5,-1e5]:
        view=decisions4(raw,cand,p)
        z=recover(x,view['fc'],view['bw'])
        m=np.stack([rho(ref,z,64),rho(ref,z,1024)],1)
        result.append(m)
        cost.append(m[:,0] if mode=='rho64' else m[:,1] if mode=='rho1024' else .2*m[:,0]+.8*m[:,1])
    return np.stack(cost,1).astype('f4'),np.stack(result,1)
def load_rewards(task,run,split,device,mini=False):
    assert split in ['train','dev']
    root=A/('prototype' if mini else 'roll')/run
    with np.load(root/((split+'_000000.npz') if mini else (split+'.npz'))) as f:r=dict(f)
    n=len(r['state'])
    if task==3:
        y=np.load(A/'t3'/(split+'_targets.npz'))['y'][:n]
        metric=np.stack([loss_np(y,z) for z in r['pred'].transpose(1,0,2)],1)
        env=-metric;v=r['values']
    else:
        src=A/'t4';data=np.load(src/(split+'_x.npz'))
        ref=np.load(src/(split+'_y.npz'))['ref'][:n]
        env,metric=utility4(r['flat'],data['iq'][:n],ref,data['cand'][:n])
        v=r['flat'][:,K+1:K+2]
    # Fixed reference subtraction. Cost is charged *after* masking for single/stream.
    delta=env-env[:,:1]
    assert np.isfinite(delta).all() and np.all(delta[:,0]==0)
    return dict(s=torch.from_numpy(r['state']).to(device),ref=torch.as_tensor(v,device=device),delta=torch.as_tensor(delta,device=device),metric=metric)
def action_logits(values,cost,tau,stream=None):
    l=(values-cost)/tau
    if stream is not None:l=torch.cat([l[:,:2],torch.where(stream,l[:,2:3],torch.full_like(l[:,2:3],-1.e4))],1)
    return torch.cat([torch.zeros_like(l[:,:1]),l],1)
def sample_group(old_logp,delta,cost,group):
    ids=torch.multinomial(old_logp.exp(),group,replacement=True)
    reward=delta.gather(1,ids)
    if mode not in ('no_cost','free'):reward=reward-cost*(ids>0).float()
    centered=reward-reward.mean(1,keepdim=True)
    adv=centered/reward.std(1,keepdim=True,unbiased=False).clamp_min(.025)
    return ids,adv
def clipped_loss(logp,old,ref,ids,adv,beta):
    ratio=(logp-old).gather(1,ids).exp()
    clipped=ratio.clamp(.8,1.2)
    sur=torch.minimum(ratio*adv,clipped*adv)
    # Exact finite-action KL to the frozen reference, no token approximation.
    divergence=(logp.exp()*(logp-ref)).sum(1)
    loss=-sur.mean()+beta*divergence.mean()
    info=torch.stack([sur.mean(),divergence.mean(),(ratio!=clipped).float().mean(),(adv.abs().amax(1)>1.e-4).float().mean()]).detach()
    return loss,info
@torch.no_grad()
def predict(m,s):
    return torch.cat([m(x) for x in s.split(512)])
def validate(v,d,task):
    score=v.detach().cpu().numpy()
    risk=d['metric'];rr=np.arange(len(score))
    if task==3:
        high=score[:,:2].max(1)
        price=float(np.median(high))
        choice=np.where(high>price,score[:,:2].argmax(1)+1,0)
        val=risk[rr,choice]
        domains=[float(x.mean()) for x in np.split(val,[8192,16384])] if len(val)==22528 else [float(val.mean())]
        return dict(score=float(np.mean(domains)),domains=domains,count=np.bincount(choice,minlength=3).tolist(),threshold=price,stream_th=float(np.median(score.max(1))))
    high=score[:,0];price=float(np.median(high));choice=(high>price).astype(int)
    val=risk[rr,choice]
    return dict(score=float(val[:,1].mean()),rho64=float(val[:,0].mean()),count=np.bincount(choice,minlength=2).tolist(),threshold=price)
def main(args):
    dev=torch.device('cuda')
    init_seed(args.seed)
    task=args.task
    assert task in (3,4)
    assert (mode not in ('rho64','rho1024') or task==4) and (mode!='no_stream' or task==3)
    assert mode!='no_kl' or args.beta==0.
    assert mode!='g2' or args.group==2
    out=(R/'tests/mini' if args.mini else W)/args.run
    out.mkdir(parents=True,exist_ok=False)
    digest=sha(W/args.parent/'best.pt')
    if not args.mini:
        root=A/'roll'/args.parent;ledger=json.loads((root/'complete.json').read_text())
        assert ledger['parent_hash']==digest
        for t in ['train','dev']:assert sha(root/(t+'.npz'))==ledger[t]
    model,score=get_sft(args.parent,task,dev,allow_trial=args.mini)
    tail=not args.head
    net=LastPolicy(model,task,tail).to(dev)
    del model;gc.collect();torch.cuda.empty_cache()
    tr,valid=[load_rewards(task,args.parent,s,dev,args.mini) for s in ['train','dev']]
    n=len(tr['s'])
    nv=validate(valid['ref'],valid,task)
    check=predict(net,valid['s'])
    err=float((check-valid['ref']).abs().max())
    assert err<.01,err
    cost=max(.001,float(nv['threshold']))
    stream_cost=max(.001,float(nv.get('stream_th',cost)))
    # The rollout prices are fixed once. Dev medians are used only to match
    # the operating budget on each final policy, not to define training rewards.
    if args.mini:cost,stream_cost=(.15,.2) if task==3 else (.05,.05)
    tau=.12 if task==3 else .07
    params=[p for p in net.parameters() if p.requires_grad]
    ff=[p for k,p in net.named_parameters() if p.requires_grad and k.startswith('ff.')]
    read=list(net.action.parameters())
    groups=[dict(params=p,lr=lr,start_lr=lr) for p,lr in [(ff,args.lr),(read,args.hlr)] if p]
    opt=torch.optim.AdamW(groups,betas=(.9,.98),weight_decay=.01,fused=True)
    meta=dict(reward_mode=mode,task=task,n=n,v=len(valid['s']),parent=args.parent,parent_hash=digest,tail=tail,args=vars(args),baseline=nv,init_drift=err,
              price=cost,stream_price=stream_cost,temperature=tau,trainable=sum(p.numel() for p in params),ffn_lora=sum(p.numel() for p in ff),
              reward_mean_gain=tr['delta'].mean(0).tolist(),reward_sd=tr['delta'].std(0).tolist())
    print('START',meta);dump(out/'meta.json',meta)
    best=np.inf;history=[];scale=16.;start=time.time();step=0
    num=args.epochs*2*math.ceil(n/args.batch)
    init={k:v.detach().clone() for k,v in net.named_parameters() if v.requires_grad}
    # No dropout. Two optimizer updates per freshly sampled group as specified.
    net.eval()
    for ep in range(args.epochs):
        stats=[]
        for ix in torch.randperm(n,device=dev).split(args.batch):
            s=tr['s'][ix];r=tr['delta'][ix]
            stream=(torch.rand(len(ix),1,device=dev)<.25) if task==3 else None
            if mode=='no_stream':stream.zero_()
            price=cost+(stream.float()*(stream_cost-cost) if stream is not None else 0.)
            def lp(v):return action_logits(v,0. if mode=='free' else price,tau,stream).log_softmax(1)
            with torch.no_grad():
                old=lp(net(s))
                ref=lp(tr['ref'][ix])
                ids,adv=sample_group(old,r,price,args.group)
                if task==3:assert not ((ids==3)&(~stream)).any()
            for rep in range(2):
                lr_set(opt,step,num,max(2,min(80,num//10)))
                loss,info=clipped_loss(lp(net(s)),old,ref,ids,adv,args.beta)
                opt.zero_grad(set_to_none=True)
                (loss*scale).backward()
                norm=reduce_grads(opt,params,scale,.5)
                if norm is None:raise FloatingPointError('nonfinite policy gradient')
                step+=1
                if rep==1:stats.append(info)
        values=predict(net,valid['s'])
        val=validate(values,valid,task)
        obj=val['score'] if task==3 else -val['score']
        rec=dict(epoch=ep+1,updates=step,valid=val,surrogate_kl_clipped_informative=torch.stack(stats).mean(0).tolist(),sec=time.time()-start)
        print('VALID',rec)
        history.append(rec)
        if obj<best:
            best=obj
            delta={k:float((v-init[k]).norm()) for k,v in net.named_parameters() if v.requires_grad}
            assert all(g>0 and np.isfinite(g) for g in delta.values()),delta
            state=dict(model=train_state(net),task=task,parent_hash=digest,parent=args.parent,score=val,tail=tail,epoch=ep+1,updates=step,delta=delta)
            atomic_pt(state,out/'best.pt')
        dump(out/'history.json',history)
    dump(out/'done.json',dict(parent_hash=digest,sha256=sha(out/'best.pt'),baseline=nv['score'],best=abs(best),seconds=time.time()-start,steps=step))
    print('DONE',args.run,nv['score'],abs(best))
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('parent');ap.add_argument('run');ap.add_argument('task',type=int)
    ap.add_argument('--head',action='store_true');ap.add_argument('--mini',action='store_true')
    ap.add_argument('--lr',type=float,default=3.e-5);ap.add_argument('--hlr',type=float,default=2.5e-5)
    ap.add_argument('--seed',type=int,default=4319);ap.add_argument('--group',type=int,default=12)
    ap.add_argument('--batch',type=int,default=256);ap.add_argument('--beta',type=float,default=.052)
    ap.add_argument('--epochs',type=int,default=5)
    main(ap.parse_args())
