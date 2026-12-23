"""Three-fold grouped OOF counterfactual experts + three all-training-data replicas.
The evaluation manifests are never opened here.
"""
import os,json,math,time,random,tempfile,shutil,hashlib,argparse
from pathlib import Path
import numpy as np, torch
from reader import EvidenceReader,MODELS,scale_y,norm_stats,per_target
from data import R,S,TRAIN,DEV,ACTIONS
def atomic(obj,p):
    tmp=p.with_suffix('.part');torch.save(obj,tmp);os.replace(tmp,p)
def fix(seed):
    torch.manual_seed(seed);random.seed(seed);np.random.seed(seed)
    torch.backends.cuda.matmul.allow_tf32=False
def load_splits(splits,device,features=True):
    dd=Path(os.getenv('PACKED',str(S/'packed')))
    xs=[];ys=[];parts=[]
    for a in splits:
        assert a in TRAIN+DEV
        x=np.load(dd/(a+'_x.npy'),mmap_mode='c')
        with np.load(dd/(a+'_supervision.npz')) as f:
            y=f['y'];p=f['part']
            assert len(x)==len(y)==len(p)
        xs.append(torch.from_numpy(x).to(device));ys.append(torch.from_numpy(y).to(device))
        parts.append(torch.from_numpy(p).to(device))
    return torch.cat(xs),torch.cat(ys),torch.cat(parts)
@torch.no_grad()
def valid(net,x,y):
    net.eval();pred=torch.cat([net(u) for u in x.split(2048)])
    loss=per_target(y,pred,net.scale).sum(2)
    mae=(pred-y[:,None,:4]).abs()
    mat=[]
    for s in [slice(0,len(x)//2),slice(len(x)//2,None)]:
        z=mae[s].mean(0)
        z[:,2]=mae[s][y[s,4]>0,:,2].mean(0)
        mat.append(z.detach().cpu().numpy().round(7).tolist())
    return float(loss.mean()),mat
def main(args):
    mode=args.mode;fold=args.fold;rep=fold%3
    seed=[41,113,257][rep]+(0 if fold<3 else 1000)
    fix(seed)
    key='%s_%d'%(mode,fold)
    where=R/'weights'/key;where.mkdir(exist_ok=True)
    if (where/'complete.json').exists():print('already complete');return
    t0=time.time();device='cuda:0'
    X,Y,F=load_splits(TRAIN,device)
    Xv,Yv,_=load_splits(DEV,device)
    if fold<3:
        use=torch.where(F%3!=rep)[0];reserved=torch.where(F%3==rep)[0]
    else:use=torch.arange(len(Y),device=device);reserved=None
    net=EvidenceReader(mode).to(device)
    print('TRAIN',key,seed,'examples',len(use),'validation',len(Yv),'inputs',X.shape,'GPU',torch.cuda.get_device_name(),flush=True)
    # Fit feature normalization only on the allowed training rows, never on held-out rows.
    net.mu,net.std=norm_stats(X[use])
    net.scale=scale_y(Y[use])
    opt=torch.optim.AdamW(net.parameters(),lr=args.lr,betas=(.9,.97),weight_decay=.01,fused=True)
    epochs=args.epochs
    best=1.e6
    journal=[]
    bn=args.batch
    best_epoch=-1
    meta=dict(mode=mode,fold=fold,seed=seed,training_examples=len(use),epochs=epochs,reader_params=sum(p.numel() for p in net.parameters()))
    for e in range(epochs):
        net.train()
        train_loss=[];order=use[torch.randperm(len(use),device=device)]
        eta=args.lr*min(1.,(e+1)/2)*(.08+.92*(1+math.cos(e*math.pi/epochs))/2)
        for pg in opt.param_groups:pg['lr']=eta
        for idx in order.split(bn):
            if len(idx)<8:continue
            out=net(X[idx])
            loss=per_target(Y[idx],out,net.scale).sum(2).mean()
            opt.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),2.)
            opt.step();train_loss.append(loss.detach())
        dev,mat=valid(net,Xv,Yv);avg=float(torch.stack(train_loss).mean())
        assert math.isfinite(dev) and math.isfinite(avg) and (dev>0)
        if dev<best:
            best=dev;best_epoch=e+1
            atomic(dict(model=net.state_dict(),epoch=e+1,**meta),where/'best.pt')
        journal.append(dict(epoch=e+1,train=avg,dev=dev,seconds=time.time()-t0,per_domain_action_mae=mat))
        print(key,e+1,'train',round(avg,6),'dev',round(dev,6),'best',best_epoch,'wall',round(time.time()-t0,1),flush=True)
        if e%4==3 or e==epochs-1:
            (where/'history.json').write_text(json.dumps(journal))
        if e+1>=24 and best_epoch<=e+1-10:break
    net.load_state_dict(torch.load(where/'best.pt',map_location=device,weights_only=True)['model'])
    net.eval()
    if fold<3:
        # Only out-of-fold predictions may supervise the acquisition and acceptance policies.
        with torch.no_grad():
            p=torch.cat([net(X[j]) for j in reserved.split(2048)])
        dest=R/'stage/oof';dest.mkdir(exist_ok=True)
        with (dest/(key+'.tmp')).open('wb') as f:np.savez(f,index=reserved.cpu().numpy(),pred=p.cpu().numpy())
        (dest/(key+'.tmp')).replace(dest/(key+'.npz'))
    info={**meta,'best_epoch':best_epoch,'best_score':best,'seconds':time.time()-t0,'actual_epochs':len(journal),
          'peak_gib':torch.cuda.max_memory_allocated()/2**30,'sha256':hashlib.sha256((where/'best.pt').read_bytes()).hexdigest()}
    (where/'history.json').write_text(json.dumps(journal))
    (where/'complete.json').write_text(json.dumps(info,indent=2))
    print('DONE',info)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--mode',choices=MODELS,required=True)
    parser.add_argument('--fold',type=int,choices=range(6),required=True)
    parser.add_argument('--epochs',type=int,default=44)
    parser.add_argument('--lr',type=float,default=.0025)
    parser.add_argument('--batch',type=int,default=1536)
    main(parser.parse_args())

