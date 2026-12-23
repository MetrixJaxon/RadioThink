"""Deployable v4 T3 inference. No labels or reference signals. Time observations are lazy."""
from pathlib import Path
import argparse,json
import numpy as np
import torch
import physics as ph
from data import R,pack_views,COL,NAMES,ACTIONS
from reader import load_reader
from policy import load_policy,act
def normalize(x):
    x=np.asarray(x)
    if x.shape[-2:]!=(2,1024):raise ValueError('expected IQ windows of shape [...,2,1024]')
    if not np.isfinite(x).all():raise ValueError('nonfinite IQ')
    x=x.astype('f4')
    power=np.mean(np.sum(x.astype(float)**2,axis=-2),axis=-1)
    if np.any(power<=1.e-18):raise ValueError('zero-power observation, cannot estimate')
    return x/np.sqrt(power).astype('f4')[...,None,None]
def pack_weights(directory,mode,device):
    readers=[load_reader(directory/(mode+'_'+str(i))/'best.pt',device) for i in (3,4,5)]
    ctrl,th=load_policy(directory/('policy_'+mode)/'best.pt',device)
    return readers,ctrl,th
class OnlineSession:
    """Label-free causal hardware moment calibration only. Explicit reset per session."""
    def __init__(self):self.reset()
    def reset(self):
        self.state=np.zeros(2,'c8');self.count=0
    def step(self,one):
        p=ph.iq_params(ph.as_complex(one))
        out=[]
        for r in p:
            out.append(self.state.copy() if self.count>=8 else r.copy())
            if abs(r[1])<.30 and abs(r[0])<.22:
                self.count+=1;self.state+=(r-self.state)/min(self.count,32)
        return np.stack(out)
class RadioThinkV4:
    def __init__(self,weights=None,mode='fusion',device='cuda:0',load_backbone=True):
        self.device=torch.device(device);self.mode=mode
        if mode not in ('physics','fusion','posterior'):raise ValueError(mode)
        self.rd,self.policy,self.th=pack_weights(Path(weights or R/'weights'),mode,self.device)
        self.llm=None
        if load_backbone and mode!='physics':
            if str(self.device)!='cuda:0':raise ValueError('use one GPU through CUDA_VISIBLE_DEVICES')
            from v3_bridge import load_v3
            self.llm=load_v3()
    @torch.no_grad()
    def predict(self,iq,fetch_next=None,budget=50,session=None,v3_cache=None,price=None):
        if int(budget) not in (0,25,50,75,100):raise ValueError('invalid budget')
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
        cheap=ph.base(x)
        h=None if session is None else session.step(x)
        # No other tool has run. Unobserved columns deliberately contain NaNs.
        v=torch.as_tensor(pack_views({'base':cheap},q),device=self.device)
        v[:,COL['cycle'].start:COL['time'].stop]=float('nan')
        usage=[]
        def acquire(a,idx):
            ids=idx.cpu().numpy()
            usage.append((ACTIONS[a],ids))
            if a==1:r=ph.cycle_view(x[ids],cheap[ids])
            elif a==2:r=ph.cal_view(x[ids],None if h is None else h[ids])
            elif a==3:
                if fetch_next is None:raise RuntimeError('no future observations available')
                nxt=normalize(fetch_next(ids))
                if nxt.shape!=(len(ids),3,2,1024):raise ValueError('expected three actual subsequent windows per requested example')
                r=ph.time_view(np.concatenate([x[ids,None],nxt],axis=1))
            else:raise ValueError(a)
            return torch.as_tensor(r,device=self.device)
        raw=act(self.rd,self.policy,v,price,meta=='stream',acquire)
        out={k:t.detach().cpu().numpy() for k,t in raw.items()}
        assert np.isfinite(out['pred']).all() and np.isfinite(out['predicted_utility']).all()
        assert sum(len(k) for _,k in usage)==int((out['action']!=0).sum())
        out['action_name']=np.array(ACTIONS)[out['action']]
        out['new_samples']=np.where(out['action']==3,3072,0)
        out['price']=np.full(n,price)
        out['direct_v3']=q['qpred']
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

