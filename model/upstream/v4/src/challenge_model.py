"""Fixed operating point. Uses IQ alone. No labels, symbol identities or session ID features."""
from challenge import R,D,N,GROUPS,C,check
import numpy as np, torch, sys
from v3_bridge import load_v3,first_pass
from parameters_live import RadioThinkV4,OnlineSession,normalize
from data import pack_views,COL
from policy import estimate
from frequency_live import AdaptiveRecovery
from frequency import features,recover,bw_features
from t4_qwen import first,second
import adaptive_tools as at
@torch.no_grad()
def predict3(model,rd,x):
    q=first_pass(model,x[:,0])
    z=at.views(x)
    mat=pack_views(z,q)
    blank=torch.as_tensor(mat.copy(),device='cuda')
    blank[:,225:816]=float('nan')
    full=torch.as_tensor(mat,device='cuda')
    session=OnlineSession()
    hist=session.step(x[:,0])
    calib=at.calibration(x[:,0],hist)
    outputs=dict(v3=q['qpred'],rule=z['cycle'][:,:1])
    for pref,m in rd.items():
        d=estimate(m.rd,full,range(4))
        ct=m.policy
        init=estimate(m.rd,blank,[0])[:,0]
        assert torch.allclose(init,d[:,0],rtol=1.e-4,atol=5.e-4)
        gain=ct.values(blank,init)
        assert torch.isfinite(gain).all()
        accepted=torch.stack([ct.gain(full,init,d[:,k],k) for k in (1,2,3)],1)
        prior=full.clone()
        prior[:,COL['calibrate']]=torch.as_tensor(calib,device='cuda')
        cand=estimate(m.rd,prior,[2])[:,0]
        outputs.update({pref+k:v.cpu().numpy() for k,v in dict(potential=d,value=gain,adv=accepted,causal=cand,causal_adv=ct.gain(prior,init,cand,2)).items()})
    return outputs
@torch.no_grad()
def predict4(m,x):
    n=len(x);a,tmp=first(m.model,x)
    v,c=features(x,a)
    mid=m.guard.choose(v,c)
    fc=c[np.arange(n),mid]
    g=m.tools['query'].predict(v)
    ask=g>m.policy['thresholds']['50']
    # Exhaustive second passes serve offline counterfactuals only. Decision already made.
    b=second(m.model,tmp,np.arange(n))
    adopt=m.tools['accept'].predict(bw_features(a,b,v))>0
    return dict(center=fc,method=mid,bw0=a[:,1],bw1=b[:,1],welch=a[:,9],query=ask,verify=adopt,value=g,v3request=a[:,8])
def main(r,w):
    assert 0<=r<w<=GROUPS;check()
    m=load_v3()
    rd={k:RadioThinkV4(mode=k,load_backbone=False) for k in ('fusion','physics')}
    t4=AdaptiveRecovery(model=m)
    a=np.load(D/'t3.npy',mmap_mode='r');b=np.load(D/'t4.npy',mmap_mode='r')
    for k in range(r,GROUPS,w):
        sl=slice(k*N,k*N+N)
        for task,x in ((3,a),(4,b)):
            out=C/'artifacts'/('t%d_%02d.npz'%(task,k))
            if out.exists():continue
            z=normalize(x[sl])
            v=predict3(m,rd,z) if task==3 else predict4(t4,z)
            assert all(len(i)==N and np.isfinite(i).all() for i in v.values())
            with out.with_suffix('.tmp').open('wb') as h:np.savez_compressed(h,**v)
            out.with_suffix('.tmp').replace(out)
        print('complete',k)
    print('DONE',r,w)
if __name__=='__main__':main(*map(int,sys.argv[1:]))
