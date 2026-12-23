"""Paired T3/T4 metrics. This module is used for scoring only."""
from defs41 import *
from frequency import recover,rho
from q4 import raw4,decisions4
FIELDS={3:['risk','sym_rate','snr_db','rolloff','cfo_fine','hit5'],4:['rho1024','rho64','fc','bw','fc_khz']}
DIRECTION={3:np.array([-1,-1,-1,-1,-1,1]),4:np.array([1,1,-1,-1,-1])}
def floats(task,arr):
    return {k:(float(v) if np.isfinite(v) else None) for k,v in zip(FIELDS[task],arr)}
def avg(a):
    valid=np.isfinite(a)
    return np.where(valid.sum(0)>0,np.where(valid,a,0.).sum(0)/valid.sum(0).clip(1),np.nan)
def metric3(y,p):
    y=np.asarray(y,dtype='f8');p=np.asarray(p,dtype='f8')
    err=abs(y[:,:4]-p)
    ok=y[:,4]>.5
    err[~ok,2]=np.nan
    return np.column_stack([loss_np(y,p),err,err[:,0]<=.05*y[:,0]])
def metric4(x,ref,fc,bw,fs,p):
    z=recover(x,p[:,0],p[:,1])
    err=abs(p[:,0]-fc)
    return np.column_stack([rho(ref,z,1024),rho(ref,z,64),err,abs(p[:,1]-bw),err*fs/1000. if np.all(fs>0) else np.full(len(x),np.nan)])
def waveform4(x,ref,fc,bw,fs,p):
    return np.concatenate([metric4(x[i:i+256],ref[i:i+256],fc[i:i+256],bw[i:i+256],fs[i:i+256],p[i:i+256]) for i in range(0,len(x),256)])
def potentials4(raw,cand):
    a=decisions4(raw,cand,1.e9);b=decisions4(raw,cand,-1.e9)
    assert np.isfinite(raw[2]).all() and not a['action'].any() and b['action'].all()
    return np.stack([np.column_stack([e['fc'],e['bw']]) for e in [a,b]],1)
def exact_calls(v,n):
    # Reproducible tie-breaking independent of targets or stored order.
    key=np.random.default_rng(5731).random(len(v));idx=np.lexsort((key,-v))
    out=np.zeros(len(v),bool);out[idx[:n]]=True
    assert int(out.sum())==n
    return out
class Paired:
    def __init__(self,task,groups,reps=2000):
        self.task=task
        unique,g=np.unique(groups,return_inverse=True)
        self.g=g;self.n=len(unique);self.reps=reps
        rng=np.random.default_rng(72031+task)
        self.b=rng.multinomial(self.n,np.full(self.n,1./self.n),size=reps).astype('f8')
        self.sign=DIRECTION[task]
    def compare(self,new,base):
        score=(new-base)*self.sign
        ans={}
        for i,name in enumerate(FIELDS[self.task]):
            val=score[:,i];ok=np.isfinite(val)
            if not ok.any():continue
            cnt=np.bincount(self.g,weights=ok,minlength=self.n)
            total=np.bincount(self.g,weights=np.where(ok,val,0),minlength=self.n)
            den=self.b@cnt;num=self.b@total;ix=den>0
            lo,hi=np.percentile(num[ix]/den[ix],[2.5,97.5])
            ans[name]=dict(gain=float(val[ok].mean()),lo=float(lo),hi=float(hi),
               better=int((val>1.e-10).sum()),worse=int((val< -1.e-10).sum()),n=int(ok.sum()))
        return ans
class Board:
    def __init__(self,t,groups,metric,regime=None):
        self.t=t;self.metric=metric
        self.n=len(groups);self.ids=np.arange(self.n)
        self.paired=Paired(t,groups);self.sign=DIRECTION[t]
        self.regime=regime
        self.out={};self.pot={};self.act={};self.chosen={};self.preds={};self.recs={};self.groups=groups
    def add(self,name,p,v=None,price=None,like=None,legacy_paid=False):
        # State 0 is no purchased observation. The historical v3 T4 system
        # is only available as an always-paid baseline and is flagged separately.
        assert p.shape[0]==self.n and np.isfinite(p).all(),name
        if like is None:
            mm=np.stack([self.metric(p[:,j]) for j in range(p.shape[1])],1)
        else:
            assert np.array_equal(self.preds[like],p)
            mm=self.pot[like]
        self.pot[name]=mm;self.preds[name]=p
        self.out[name]={};self.act[name]={};self.chosen[name]={}
        modes={'operating':None}
        if v is not None:
            nact=p.shape[1]-1
            assert v.shape==(len(p),nact) and np.isfinite(v).all()
            priority=v.max(1);top=v.argmax(1)+1
            modes={'operating':priority>price}
            modes.update({'exact%d'%q:exact_calls(priority,self.n*q//100) for q in [0,25,50,75,100]})
            self.recs[name+'_priority']=priority
            self.recs[name+'_top']=top
            self.recs[name+'_values']=v
        for key,call in modes.items():
            choice=np.zeros(self.n,int) if call is None else np.where(call,top,0)
            self.act[name][key]=choice
            s=mm[self.ids,choice];self.chosen[name][key]=s
            count=np.bincount(choice,minlength=p.shape[1])
            row=dict(**floats(self.t,avg(s)),calls=self.n if legacy_paid else int((choice>0).sum()),
                     counts=[0,self.n] if legacy_paid else count.tolist(),threshold=float(price) if key=='operating' and v is not None else None)
            if v is not None:
                mix=(count/self.n)[None,:,None]
                random=np.sum(mm*mix,axis=1)
                row['random']=floats(self.t,avg(random))
                row['zero_changes']=int(np.sum((choice>0)&(np.abs(s[:,0]-mm[:,0,0])<=1.e-10)))
                if key in ('operating','exact50'):
                    row['vs_stop']=self.paired.compare(s,mm[:,0])
                    row['vs_random']=self.paired.compare(s,random)
            if key in ('operating','exact50'):
                if self.regime is not None:
                    row['by_regime']={str(int(g)):dict(n=int((self.regime==g).sum()),**floats(self.t,avg(s[self.regime==g]))) for g in np.unique(self.regime)}
                self.recs[name+'_'+key+'_act']=choice
                self.recs[name+'_'+key+'_pred']=p[self.ids,choice]
                self.recs[name+'_'+key+'_metric']=s
            self.out[name][key]=row
        self.out[name]['force']=[floats(self.t,avg(mm[:,i])) for i in range(p.shape[1])]
    def summarize(self,pairs):
        compare={}
        for a,b in pairs:
            k=a+'_vs_'+b
            compare[k]={}
            for mode in ('operating','exact50'):
                if not all(mode in self.act[h] for h in [a,b]):continue
                new=self.chosen[a][mode];old=self.chosen[b][mode]
                result=self.paired.compare(new,old)
                ia=self.act[a][mode];ib=self.act[b][mode]
                entry=dict(effects=result,n_changed=int(np.sum(ia!=ib)))
                if self.pot[a].shape==self.pot[b].shape:
                    # Sequential decomposition: swap in new readouts first
                    # under the old actions, then swap in new choices.
                    hybrid=self.pot[a][self.ids,ib]
                    entry['readout_at_old_actions']=floats(self.t,avg((hybrid-old)*self.sign))
                    entry['reallocating_new_readout']=floats(self.t,avg((new-hybrid)*self.sign))
                    assert np.allclose(avg((new-old)*self.sign),avg((new-hybrid)*self.sign)+avg((hybrid-old)*self.sign),equal_nan=True)
                compare[k][mode]=entry
        return dict(task=self.t,n=self.n,groups=self.paired.n,replicates=self.paired.reps,models=self.out,paired=compare)
