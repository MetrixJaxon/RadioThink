"""Live v4.1. Input = normalized or unnormalized IQ. No target fields.
States are causally separated. Paid observations are evaluated only on request.
"""
from roll_core import *
from pack41 import encode
from edge_net import evidence,models,average
from reader import load_reader
from policy import estimate
from t4phy41 import initial,revisit,recover,ALL
from serve import normalize
from data import COL
import adaptive_tools as at
import argparse
class Measure:
    def __init__(self,device):
        self.device=device
        self.base=[load_reader(B/'weights'/('physics_%d'%i)/'best.pt',device) for i in [3,4,5]]
        self.edge=[models('physics',k,device) for k in ('base','cycle')]
    @torch.no_grad()
    def get(self,a,xx,obs,raw0=None,base=None,cheap=None):
        # Unobserved tool columns contain NaNs, so accidental use is fatal.
        if a==2:
            # After strip() both residual means are mathematically zero.
            # Pin Re(mean), Im(mean), abs(mean) before the reader and projector.
            # The IQ impropriety statistic in the last column is left intact.
            obs=obs.copy()
            obs[:,223:226]=0.
        x=torch.full((len(xx),816),float('nan'),device=self.device)
        x[:,COL['base']]=torch.as_tensor(obs if a==0 else cheap,device=self.device)
        if a:x[:,COL[ACTIONS[a]]]=torch.as_tensor(obs,device=self.device)
        raw=estimate(self.base,x,[a])[:,0].cpu().numpy()
        assert np.isfinite(raw).all()
        pred=None;sc=None
        if a in (0,1):
            ps,sc=evidence(xx,raw,raw0 if a else raw,a==1)
            pred=average(self.edge[a],torch.as_tensor(ps,device=self.device),torch.as_tensor(sc,device=self.device)).cpu().numpy()
        return encode(a,base,raw,obs,pred,sc),raw
    def first(self,x):
        cheap=at.cheap(x)
        z,raw=self.get(0,x,cheap)
        return z,(x,cheap,raw,z[:,:4])
    def later(self,a,indices,state,fetch=None):
        x,ch,raw,base=(v[indices] for v in state)
        if a==1:obs=at.cycle(x,ch)
        elif a==2:obs=at.calibration(x)
        elif a==3 and fetch is not None:
            nxt=normalize(fetch(indices))
            assert nxt.shape==(len(indices),3,2,1024)
            obs=at.more(np.concatenate([x[:,None],nxt],1))
        else:raise ValueError('observation unavailable')
        return self.get(a,x,obs,raw,base,ch)[0]
    def full(self,iq):
        # Diagnostic replay only. All potential observations are measured once.
        x=normalize(iq[:,0])
        z,state=self.first(x)
        more=(lambda idx:iq[idx,1:]) if iq.shape[1]==4 else None
        rows=[z]
        for a in range(1,4 if more else 3):
            rows.append(self.later(a,np.arange(len(x)),state,more))
        return np.stack(rows,1)
def asbatch(iq):
    q=np.asarray(iq)
    if np.iscomplexobj(q) or q.ndim!=3 or q.shape[1:]!=(2,1024) or not len(q):raise ValueError('use real arrays [N,2,1024] with I,Q channels')
    return normalize(q)
class Live:
    def __init__(self,task,run,policy=None,device='cuda:0',prototype=False):
        self.task=task;self.dev=torch.device(device)
        self.net,self.th=get_sft(run,task,self.dev,allow_trial=prototype)
        self.rl=None
        if policy:
            obj=json.loads((W/policy/'meta.json').read_text())
            assert obj['parent']==run and obj['parent_hash']==sha(W/run/'best.pt')
            self.rl,self.th=get_policy(policy,self.net,task,self.dev)
        if task==3:self.physical=Measure(self.dev)
        if prototype:self.th=dict(self.th)
    def ten(self,z):return torch.as_tensor(z,device=self.dev)
    @torch.no_grad()
    def estimate(self,iq,fetch=None,price=None):
        if self.task!=3:raise ValueError('not a T3 model')
        x=asbatch(iq);m=self.net;n=len(x)
        z,state=self.physical.first(x);u=self.ten(z);xx=self.ten(x)
        if m.rfnet.big:
            base,val,kv,s=first3(m,xx,u)
            if self.rl is not None:val=self.rl(s)
        else:base,val,_=m(xx,u)
        th=self.th['stream_th' if fetch is not None else 'threshold'] if price is None else float(price)
        avail=3 if fetch is not None else 2
        gain,k=val[:,:avail].max(1)
        call=torch.where(gain>th,k+1,0)
        sel=torch.where(call>0)[0];p=base.clone()
        if len(sel):
            ids=sel.cpu().numpy();act=call[sel]
            v=np.zeros((len(ids),WIDTH),'f4')
            for j in range(1,1+avail):
                mask=(act==j).cpu().numpy()
                if np.any(mask):v[mask]=self.physical.later(j,ids[mask],state,fetch)
            v=self.ten(v)
            if m.rfnet.big:
                kv.batch_select_indices(sel)
                h=m.norm(suffix(m,kv,v,act));p[sel]=m.out(h,v,base[sel],act)
            else:p[sel]=m(xx[sel],u[sel],v,act)[2]
        out=npbatch(dict(pred=p,before=base,action=call,values=val))
        assert np.isfinite(out['pred']).all() and np.isfinite(out['values']).all()
        out.update(action_name=np.array(ACTIONS)[out['action']],extra_samples=np.where(out['action']==3,3072,0),
                   threshold=np.full(n,th),fields=np.tile(np.array(NAMES),(n,1)))
        return out
    @torch.no_grad()
    def recovery(self,iq,price=None):
        if self.task!=4:raise ValueError('not a T4 model')
        x=asbatch(iq);m=self.net;n=len(x)
        u,cand=initial(x);x0=self.ten(x);z0=self.ten(u)
        if m.rfnet.big:
            q,b,val,kv,s=first4(m,x0,z0)
            if self.rl is not None:val=self.rl(s)[:,0]
        else:q,b,val,_,_=m(x0,z0)
        th=self.th['threshold'] if price is None else float(price)
        val=val.cpu().numpy();call=val>th
        initial_id=q.argmax(1).cpu().numpy()
        method=initial_id.copy()
        first_fc=cand[np.arange(n),method]
        first_bw=b.cpu().numpy()
        fc=first_fc.copy();bw=first_bw.copy()
        ids=np.flatnonzero(call)
        if len(ids):
            x1,z1,c=revisit(x[ids],u[ids],cand[ids])
            ix=self.ten(ids);v=self.ten(z1);xx=self.ten(x1)
            if m.rfnet.big:
                kv.batch_select_indices(ix)
                h=suffix(m,kv,v,torch.ones_like(ix),xx)
                q1,b1=m.decode(h,z0[ix,1])
            else:_,_,_,q1,b1=m(x0[ix],z0[ix],xx,v)
            method[ids]=q1.argmax(1).cpu().numpy()
            fc[ids]=c[np.arange(len(ids)),method[ids]]
            bw[ids]=b1.cpu().numpy()
        y=recover(x,fc,bw)
        assert np.isfinite(y).all() and np.isfinite(val).all()
        return dict(recovered=y,fc=fc,bw=bw,value=val,action=call,threshold=np.full(n,th),
                    candidate=np.array(ALL)[method],method=method,initial_id=initial_id,
                    initial_fc=first_fc,initial_bw=first_bw,filter_center=u[:,0],filter_width=u[:,1])
def main():
    p=argparse.ArgumentParser()
    p.add_argument('task',type=int,choices=[3,4]);p.add_argument('run')
    p.add_argument('iq',type=Path);p.add_argument('out',type=Path)
    p.add_argument('--policy');p.add_argument('--batch',type=int,default=32)
    p.add_argument('--price',type=float,help='optional explicit gate threshold. Defaults to dev calibration')
    a=p.parse_args()
    if a.out.exists() or a.batch<=0:p.error('choose an unused output path and positive batch size')
    x=np.load(a.iq,mmap_mode='r',allow_pickle=False)
    if x.ndim==3:x=x[:,None]
    if x.ndim!=4 or x.shape[1] not in ((1,4) if a.task==3 else (1,)) or x.shape[-2:]!=(2,1024) or not len(x):
        p.error('use [N,2,1024], or [N,4,2,1024] of contiguous windows for T3 only')
    m=Live(a.task,a.run,a.policy);batches=[]
    for i in range(0,len(x),a.batch):
        q=x[i:i+a.batch,0]
        if a.task==3:
            fetch=(lambda ids:x[ids+i,1:]) if x.shape[1]==4 else None
            r=m.estimate(q,fetch,a.price)
        else:r=m.recovery(q,a.price)
        batches.append(r)
    rows={k:np.concatenate([r[k] for r in batches]) for k in batches[0]}
    with a.out.open('xb') as h:np.savez_compressed(h,**rows)
    print('records',len(x),'actions',np.bincount(rows['action'].astype('i8')))
if __name__=='__main__':main()
