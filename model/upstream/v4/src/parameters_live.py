"""RadioThink v4b, parameter estimation from IQ with optional requested observations.
Training and deployment share the exact readouts, acquisition policy and physical tools.
"""
from pathlib import Path
import argparse, json
import numpy as np
import torch
import adaptive_tools as at
from data import R,pack_views,COL,NAMES,ACTIONS
from policy import act
from serve import OnlineSession,pack_weights,normalize
class RadioThinkV4:
    def __init__(self,weights=None,mode='fusion',device='cuda:0',load_backbone=True):
        self.device=torch.device(device);self.mode=mode
        if mode not in ('physics','fusion','posterior'):raise ValueError(mode)
        self.rd,self.policy,self.th=pack_weights(Path(weights or R/'guarded/weights'),mode,self.device)
        self.llm=None
        if load_backbone and mode!='physics':
            if str(self.device)!='cuda:0':raise ValueError('use one GPU through CUDA_VISIBLE_DEVICES')
            from v3_bridge import load_v3
            self.llm=load_v3()
    @torch.no_grad()
    def predict(self,iq,fetch_next=None,budget=50,session=None,v3_cache=None,price=None):
        if int(budget) not in (0,25,50,75,100):raise ValueError('invalid budget')
        if np.iscomplexobj(iq):raise ValueError('stack real and imaginary parts along axis -2')
        x=normalize(iq)
        if x.ndim!=3 or not len(x):raise ValueError('supply a nonempty batch [N,2,1024]')
        n=len(x);meta='stream' if fetch_next is not None else 'single'
        if price is None:price=self.th[meta][str(int(budget))]
        if self.mode=='physics':
            q=dict(qpred=np.zeros((n,4)),qprob=np.zeros((n,4,256)),ok=np.zeros((n,4)),qhidden=np.zeros((n,2560)))
        elif v3_cache is not None:q=v3_cache
        else:
            if self.llm is None:raise ValueError('missing v3 backbone or cached inference')
            from v3_bridge import first_pass
            q=first_pass(self.llm,x)
        cheap=at.cheap(x)
        h=None if session is None else session.step(x)
        # No other tool has run. Unobserved columns deliberately contain NaNs.
        v=torch.as_tensor(pack_views({'base':cheap},q),device=self.device)
        v[:,COL['cycle'].start:COL['time'].stop]=float('nan')
        usage=[]
        def acquire(a,idx):
            ids=idx.cpu().numpy()
            usage.append((ACTIONS[a],ids))
            if a==1:r=at.cycle(x[ids],cheap[ids])
            elif a==2:r=at.calibration(x[ids],None if h is None else h[ids])
            elif a==3:
                if fetch_next is None:raise RuntimeError('no future observations available')
                nxt=normalize(fetch_next(ids))
                if nxt.shape!=(len(ids),3,2,1024):raise ValueError('expected three actual subsequent windows per requested example')
                r=at.more(np.concatenate([x[ids,None],nxt],axis=1))
            else:raise ValueError(a)
            return torch.as_tensor(r,device=self.device)
        raw=act(self.rd,self.policy,v,price,meta=='stream',acquire)
        out={k:t.detach().cpu().numpy() for k,t in raw.items()}
        assert np.isfinite(out['pred']).all() and np.isfinite(out['predicted_utility']).all()
        assert sum(len(k) for _,k in usage)==int((out['action']!=0).sum())
        out['action_name']=np.array(ACTIONS)[out['action']]
        out['new_samples']=np.where(out['action']==3,3072,0)
        out['price']=np.full(n,price)
        if self.mode!='physics':out['direct_v3']=q['qpred']
        out['available_actions']=np.tile(np.asarray([True,True,True,fetch_next is not None],dtype=bool),(n,1))
        out['fields']=np.tile(np.array(NAMES),(n,1))
        return out
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('iq',help='float IQ .npy [N,2,1024] or [N,4,2,1024]')
    a.add_argument('out',help='prediction .npz')
    a.add_argument('--budget',type=int,default=50,choices=[0,25,50,75,100])
    a.add_argument('--batch',type=int,default=32)
    a.add_argument('--mode',choices=['fusion','physics','posterior'],default='fusion')
    a.add_argument('--causal-session',action='store_true',help='one ordered receiver session per input')
    a.add_argument('--cpu',action='store_true',help='physics ablation only')
    opt=a.parse_args()
    if opt.cpu and opt.mode!='physics':a.error('Qwen needs a GPU')
    if opt.batch<=0:a.error('batch must be positive')
    if Path(opt.out).exists():a.error('output exists')
    x=np.load(opt.iq,mmap_mode='r',allow_pickle=False)
    if x.ndim==3:x=x[:,None]
    if x.ndim!=4 or x.shape[1] not in (1,4) or x.shape[2:]!=(2,1024) or not len(x):a.error('invalid input shape')
    session=OnlineSession() if opt.causal_session else None
    m=RadioThinkV4(mode=opt.mode,device='cpu' if opt.cpu else 'cuda:0')
    out=[]
    for i in range(0,len(x),opt.batch):
        fetch=(lambda ids:x[i+ids,1:]) if x.shape[1]==4 else None
        out.append(m.predict(x[i:i+opt.batch,0],fetch,opt.budget,session))
    d={k:np.concatenate([r[k] for r in out]) for k in out[0]}
    with open(opt.out,'xb') as f:np.savez(f,**d)
    print(json.dumps({'n':len(x),'action_counts':np.bincount(d['action'],minlength=4).tolist(),'extra_samples':int(d['new_samples'].sum())}))

