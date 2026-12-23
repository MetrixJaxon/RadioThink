"""Exploratory fixed-budget policy experiment F, isolated from D, E and H.
An allocation picks ONE observation for ONE of two independent training rows.
The other row has its STOP return. No sample sees the other's signal or tokens.
There is no pair input in the deployed model. See config/supplement.json.
"""
import sys
from grpo41 import *
from ledger41 import seeds
def allocation_logits(v,tau,stream=None):
    count,k=v.shape
    assert count%2==0 and k in (1,3)
    x=v.reshape(-1,2,k)/tau
    if k==3:
        assert stream.shape==(count//2,1,1)
        time=x[:,:,2:]
        x=torch.cat([x[:,:,:2],torch.where(stream,time,torch.full_like(time,-1.e4))],2)
    return x.flatten(1)
def alloc_rewards(delta):
    assert delta.shape[0]%2==0 and torch.all(delta[:,0]==0)
    return delta[:,1:].reshape(delta.shape[0]//2,-1)
def make_pairs(n,dev):
    order=torch.randperm(n,device=dev)
    if n%2:order=torch.cat((order,order[:1]))
    return order
def validate_design():
    # Exact check of the joint returns, permutation equivariance and masking.
    init_seed(7630)
    for k,tau in [(1,.07),(3,.12)]:
        n=12
        v=torch.randn(n,k)*.05
        delta=torch.cat([torch.zeros(n,1),torch.randn(n,k)],1)
        stream=(torch.arange(n//2)%2==0).reshape(-1,1,1) if k==3 else None
        def lp(x):return allocation_logits(x,tau,stream).log_softmax(1)
        a=lp(v);b=lp(v+.027)
        assert torch.allclose(a.exp(),b.exp(),atol=1.e-6)
        assert torch.allclose(lp(v.view(n//2,2,k).flip(1).reshape(n,k)),a.roll(k,dims=1),atol=1.e-6)
        tab=alloc_rewards(delta)
        for i in range(len(tab)):
            for j in range(2*k):
                r,b=divmod(j,k)
                expected=delta[2*i+r,1+b]+delta[2*i+1-r,0]
                assert tab[i,j]==expected
                if k==3 and b==2 and not stream[i,0,0]:assert a[i,j].exp()==0.
        # Changing the absolute paid price must not affect pair ordering.
        ids,adv=sample_group(a,tab,0.,12)
        assert torch.isfinite(adv).all()
        if k==3:assert not (((ids%k)==2)&~stream.flatten()[:,None]).any()
        train=v.clone().requires_grad_()
        loss,_=clipped_loss(lp(train),a,a,ids,adv,.052)
        loss.backward()
        assert torch.isfinite(train.grad).all() and train.grad.abs().sum()>0.
        assert train.grad.sum().abs()<2.e-6
    for n in (14329,236600):
        ix=make_pairs(n,'cpu')
        assert len(ix)==n+(n%2) and torch.unique(ix).numel()==n
        assert not (ix[::2]==ix[1::2]).any()
        assert all(len(u)%2==0 for u in ix.split(256))
    spec=json.loads((R/'config/supplement.json').read_text())
    assert sha(R/'config/plan.json')==spec['planHash']
    print('PASS pair allocation, masking, return, shift invariance and gradient')
    return dict(allocation=True,only_one_paid=True,return_check=True,mask=True,shift_invariant=True,
                gradient=True,all_rows=True,plan=sha(R/'config/supplement.json'))
def train(t,seed):
    assert seed in seeds(t)
    dev=torch.device('cuda:0')
    init_seed(seed+1100)
    parent='t%d_lora%d'%(t,seed)
    run='t%d_pair%d'%(t,seed)
    spec=json.loads((R/'config/supplement.json').read_text())
    assert run in spec['models'] and sha(R/'config/plan.json')==spec['planHash']
    epochs=5 if t==3 else 10
    args=dict(parent=parent,run=run,task=t,head=False,mini=False,epochs=epochs,seed=seed+1100,
              lr=3.e-5,hlr=2.5e-5,group=12,batch=256,beta=.052)
    root=A/'roll'/parent
    digest=sha(W/parent/'best.pt')
    receipt=json.loads((root/'complete.json').read_text())
    assert receipt['parent_hash']==digest
    for k in ['train','dev']:assert sha(root/(k+'.npz'))==receipt[k]
    model,_=get_sft(parent,t,dev)
    net=LastPolicy(model,t,True).to(dev)
    del model;gc.collect();torch.cuda.empty_cache()
    tr,dv=[load_rewards(t,parent,s,dev,False) for s in ['train','dev']]
    n=len(tr['s']);nv=validate(dv['ref'],dv,t)
    drift=float((predict(net,dv['s'])-dv['ref']).abs().max())
    assert drift<.01,drift
    params=[p for p in net.parameters() if p.requires_grad]
    ff=[p for k,p in net.named_parameters() if p.requires_grad and k.startswith('ff.')]
    read=list(net.action.parameters())
    groups=[dict(params=p,lr=r,start_lr=r) for p,r in [(ff,args['lr']),(read,args['hlr'])]]
    tau=.12 if t==3 else .07
    opt=torch.optim.AdamW(groups,betas=(.9,.98),weight_decay=.01,fused=True)
    meta=dict(task=t,n=n,v=len(dv['s']),parent=parent,parent_hash=digest,tail=True,args=args,
        baseline=nv,init_drift=drift,temperature=tau,trainable=sum(p.numel() for p in params),
        ffn_lora=sum(p.numel() for p in ff),supplement=sha(R/'config/supplement.json'),paired=True,
        pairs_per_epoch=(n+1)//2,duplicate_per_epoch=n%2,group_size=12,
        scope='One paid view per random pair in training only. Calibrate a threshold for single-record use.')
    out=W/run;out.mkdir(exist_ok=False)
    dump(out/'meta.json',meta)
    print('START',meta)
    best=np.inf;history=[];start=time.time();step=0;scale=16.
    total=epochs*2*math.ceil(n/args['batch'])
    init={k:v.detach().clone() for k,v in net.named_parameters() if v.requires_grad}
    net.eval()
    for ep in range(epochs):
        stats=[]
        for ix in make_pairs(n,dev).split(args['batch']):
            s=tr['s'][ix];table=alloc_rewards(tr['delta'][ix]);k=table.shape[1]//2
            stream=(torch.rand(len(ix)//2,1,1,device=dev)<.25) if t==3 else None
            def lp(v):return allocation_logits(v,tau,stream).log_softmax(1)
            with torch.no_grad():
                old=lp(net(s));ref=lp(tr['ref'][ix])
                # Exactly one paid observation regardless of the allocation.
                ids,adv=sample_group(old,table,0.,args['group'])
                if t==3:assert not (((ids%k)==2)&~stream.flatten()[:,None]).any()
            for j in (0,1):
                lr_set(opt,step,total,max(2,min(80,total//10)))
                loss,info=clipped_loss(lp(net(s)),old,ref,ids,adv,args['beta'])
                opt.zero_grad(set_to_none=True)
                (loss*scale).backward()
                norm=reduce_grads(opt,params,scale,.5)
                if norm is None:raise FloatingPointError('nonfinite pair gradient')
                step+=1
                if j==1:stats.append(info)
        score=validate(predict(net,dv['s']),dv,t)
        goal=score['score'] if t==3 else -score['score']
        result=dict(epoch=ep+1,updates=step,valid=score,surrogate_kl_clipped_informative=torch.stack(stats).mean(0).tolist(),sec=time.time()-start)
        print('VALID',result);history.append(result)
        if goal<best:
            best=goal
            diff={k:float((q-init[k]).norm()) for k,q in net.named_parameters() if q.requires_grad}
            assert all(np.isfinite(v) for v in diff.values())
            assert all(v>0 for k,v in diff.items() if k!='action.bias')
            obj=dict(model=train_state(net),task=t,parent_hash=digest,parent=parent,score=score,tail=True,
                     epoch=ep+1,updates=step,delta=diff,paired=True)
            atomic_pt(obj,out/'best.pt')
        dump(out/'history.json',history)
    assert total==step
    dump(out/'done.json',dict(parent_hash=digest,sha256=sha(out/'best.pt'),baseline=nv['score'],best=abs(best),seconds=time.time()-start,steps=step))
    print('DONE',run,nv['score'],abs(best))
if __name__=='__main__':
    if sys.argv[1]=='--test':dump(R/'tests/check_allocation.json',validate_design())
    else:train(int(sys.argv[1]),int(sys.argv[2]))
