"""Fit post-action verifiers and then pre-action utility models on disjoint roles."""
import argparse,json,time,hashlib
from pathlib import Path
import numpy as np
import torch
from data import S,R,TRAIN,DEV,ACTIONS
from train_reader import load_splits,atomic,fix
from reader import load_reader,scale_y,per_target,norm_stats
from policy import Controller,estimate,revision_input,cheap_input
def learn(net,f,t,seed,epochs=15):
    fix(seed)
    net.mu,net.sd=norm_stats(f)
    net.loc=t.mean(0);net.amp=t.std(0).clamp_min(.001)
    opt=torch.optim.AdamW(net.parameters(),lr=.0016,weight_decay=.025,fused=True)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=epochs,eta_min=.00015)
    hist=[]
    for it in range(epochs):
        net.train();l=[]
        for ids in torch.randperm(len(f),device=f.device).split(1024):
            err=(net(f[ids])-t[ids])/net.amp
            loss=(err**2).mean()
            opt.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step();l.append(loss.detach())
        sch.step();hist.append(float(torch.stack(l).mean()))
    assert np.isfinite(hist).all()
    net.eval()
    return hist
def read_oof(mode,parts):
    out=np.full((len(parts),4,4),np.nan,'f4')
    for a in range(3):
        p=np.load(S/'oof'/('%s_%d.npz'%(mode,a)))
        ix=p['index']
        assert np.array_equal(ix,np.where(parts%3==a)[0])
        assert not np.isfinite(out[ix]).any()
        out[ix]=p['pred']
    assert np.isfinite(out).all()
    return out
def dev_threshold(values):
    out={}
    for k,name in [(2,'single'),(3,'stream')]:
        v=values[:,:k].max(1)
        out[name]={'0':1.e4,'25':max(0.,float(np.quantile(v,.75))),'50':max(0.,float(np.quantile(v,.50))),
                   '75':max(0.,float(np.quantile(v,.25))),'100':-1.e4}
    return out
def train(mode):
    start=time.time()
    fix(34347)
    d='cuda:0'
    x,y,g=load_splits(TRAIN,d);xv,yv,_=load_splits(DEV,d)
    rd=[load_reader(R/'weights'/('%s_%d'%(mode,i))/'best.pt',d) for i in range(3,6)]
    device=next(rd[0].parameters()).device
    ctrl=Controller(mode).to(device)
    ctrl.scale=scale_y(y)
    p=torch.from_numpy(read_oof(mode,g.cpu().numpy())).to(d)
    verify=torch.where(g<3)[0];route=torch.where(g>=3)[0]
    assert len(verify)+len(route)==len(x)
    print('roles',len(verify),len(route),ctrl.scale)
    losses=per_target(y,p,ctrl.scale)
    hist={}
    p_ok=p.clone()
    for a in (1,2,3):
        feat=revision_input(x,p[:,0],p[:,a],a,mode,ctrl.scale)
        # Regression on realized signed per-field utility changes, not imitation
        # of an oracle whose answer is unavailable at deployment.
        target=losses[:,0]-losses[:,a]
        hist[ACTIONS[a]]=learn(ctrl.accept[a-1],feat[verify],target[verify],440+a)
        with torch.no_grad():
            ghat=ctrl.accept[a-1](feat)
            p_ok[:,a]=torch.where(ghat>0,p[:,a],p[:,0])
        print('verify',a,hist[ACTIONS[a]][-1],float((ghat[route]>0).float().mean()))
    gain=per_target(y,p_ok,ctrl.scale).sum(2)
    truth=gain[:,:1]-gain[:,1:]
    feat=cheap_input(x,p[:,0],mode,ctrl.scale)
    hist['route']=learn(ctrl.route,feat[route],truth[route],1343,epochs=16)
    ctrl.eval()
    with torch.no_grad():
        pv=torch.cat([estimate(rd,xx,range(4)) for xx in xv.split(1024)])
        vv=ctrl.values(xv,pv[:,0])
        th=dev_threshold(vv.cpu().numpy())
        score_raw=per_target(yv,pv,ctrl.scale).sum(2)
        calibrated=pv.clone()
        for a in (1,2,3):
            calibrated[:,a]=ctrl.verify(xv,pv[:,0],pv[:,a],a)
        score=per_target(yv,calibrated,ctrl.scale).sum(2)
        # Held-out dev data chooses the best constant tool for the two hardware regimes.
        fixed={k:int(score[:,1:n+1].mean(0).argmin())+1 for k,n in [('single',2),('stream',3)]}
        # Make unseen-tool leakage a hard error. The controller must ignore all paid views.
        poisoned=xv[:256].clone();poisoned[:,225:816]=float('nan')
        pv0=estimate(rd,poisoned,[0])[:,0]
        alt=ctrl.values(poisoned,pv0)
        assert torch.isfinite(alt).all()
        assert torch.allclose(pv0,pv[:256,0],atol=5.e-4,rtol=1.e-4)
        assert torch.allclose(alt,vv[:256],atol=5.e-4,rtol=1.e-4)
    w=R/'weights'/('policy_'+mode)
    w.mkdir(exist_ok=True)
    atomic(dict(mode=mode,model=ctrl.state_dict(),thresholds=th,fixed=fixed),w/'best.pt')
    report=dict(mode=mode,verifier_n=len(verify),router_n=len(route),thresholds=th,fixed=fixed,
                development_risk_before=score_raw.mean(0).cpu().tolist(),development_risk_after=score.mean(0).cpu().tolist(),
                verifier_route_hist=hist,train_scale=ctrl.scale.cpu().tolist(),leak_test='PASS',seconds=time.time()-start,
                sha256=hashlib.sha256((w/'best.pt').read_bytes()).hexdigest())
    (w/'complete.json').write_text(json.dumps(report,indent=2))
    print('DONE',mode,th,report['development_risk_after'])
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['fusion','physics','posterior']);a=p.parse_args()
    train(a.mode)

