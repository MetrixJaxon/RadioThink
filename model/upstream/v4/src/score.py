"""Score after freeze only. Offline full-information counterfactuals and paired effects."""
from pathlib import Path
import numpy as np, json, sys, os, hashlib, csv
R=Path(__file__).resolve().parents[1]; S=R/'stage'
A=['stop','cycle','calibrate','time']
FIELDS=['sym_rate','snr_db','rolloff','cfo_fine']
MODES=['fusion','physics','posterior']
def roundf(x,n=10):
    return round(float(x),n) if np.isfinite(float(x)) else None
def summary(y,z):
    return dict(mae=[roundf(a.mean()) for a in abserr(y,z)],
        r2=[roundf(1-np.mean((v-q)**2)/np.var(q),6) if np.var(q)>1.e-14 else None for q,v in fields(y,z)],
        p90=[roundf(np.percentile(a,90)) for a in abserr(y,z)],
        sym_hit_5pct=roundf(np.mean(abs(y[:,0]-z[:,0])<=y[:,0]*.05),6))
def fields(y,z):
    for j in range(z.shape[1]):
        m=(y[:,4]>.5) if j==2 else np.ones(len(y),bool)
        yield y[m,j].astype(float),z[m,j].astype(float)
def abserr(y,z):return [abs(q-v) for q,v in fields(y,z)]
def utility_loss(y,z,scale):
    w=np.ones_like(z)
    w[:,2]=y[:,4]
    return (np.abs(z-y[:,:4])*w/scale).sum(1)/w.sum(1)
def same_mix(y,z,counts):
    # Exact marginal expectation of random assignment with fixed per-action counts.
    s=np.array([summary(y,z[:,j])['mae'] for j in range(len(counts))])
    return [roundf(v) for v in np.asarray(counts)@s/len(y)]
def policy(d,k,price,causal=False):
    v=d['value'][:,:k]
    i=np.arange(len(v))
    choose=np.where(v.max(1)>price,v.argmax(1)+1,0)
    raw=d['potential'][:,:k+1].copy()
    accept=d['adv'][:,:k].copy()>0
    if causal:
        raw[:,2]=d['causal'];accept[:,1]=d['causal_adv']>0
    checked=raw.copy()
    checked[:,1:]=np.where(accept,raw[:,1:],raw[:,:1])
    sel=checked[i,choose]
    return sel,choose,checked,raw[i,choose],accept
def paired(y,base,new):
    dx=np.abs(new-y[:,:4])-np.abs(base-y[:,:4])
    out=[]
    for j in range(4):
        x=dx[y[:,4]>.5,j] if j==2 else dx[:,j]
        tol=[1.e-7,1.e-5,1.e-7,1.e-9][j]
        out.append(dict(better=int((x< -tol).sum()),worse=int((x>tol).sum()),tie=int((abs(x)<=tol).sum()),mae_change=roundf(x.mean())))
    return out
def bootstrap(y,baseline,new,groups):
    """Paired cluster bootstrap by CSPB group or simulated receiver, never by antenna."""
    ids,ii=np.unique(groups,return_inverse=True)
    rg=np.random.default_rng(375)
    H=rg.integers(0,len(ids),size=(1500,len(ids)))
    ans=[]
    for k in range(4):
        valid=(y[:,4]>.5) if k==2 else np.ones(len(y),bool)
        gain=abs(baseline[:,k]-y[:,k])-abs(new[:,k]-y[:,k])
        n=np.bincount(ii,weights=valid.astype(float));s=np.bincount(ii,weights=gain*valid)
        b=s[H].sum(1)/np.maximum(n[H].sum(1),1)
        ans.append([roundf(t) for t in np.percentile(b,[2.5,97.5])])
    return ans
def controls(tag,y,q):
    raw=S/'merged'/('raw_'+tag+'.npz')
    r={'neutral_v3':summary(y,q)}
    if raw.exists():
        r['replay_v3']=summary(y,np.load(raw)['qpred'])
    z=np.load(S/'tools'/(tag+'.npz'))
    r['old_dsp']=summary(y,z['old_dsp'])
    r['psd']=summary(y,z['base'][:,:2])
    r['combined_physics']=summary(y,z['cycle'][:,:1])
    a=np.load(R/'artifacts/predictions'/('neural_'+tag+'.npz'))
    r['neural']=summary(y,a['potential'][:,0])
    return r
def metrics(tag):
    z=np.load(S/'meta'/(tag+'.npz'))
    y=z['y']
    q=np.load(S/'merged'/(tag+'.npz'))['qpred']
    out=dict(n=len(y),rolloff_valid=int(y[:,4].sum()),controls=controls(tag,y,q))
    variants=['single']+(['stream'] if tag!='b210' else [])
    for mode in MODES:
        f=R/'artifacts/predictions'/(mode+'_'+tag+'.npz')
        d=dict(np.load(f,allow_pickle=False))
        w=json.loads((R/'weights'/('policy_'+mode)/'complete.json').read_text())
        scale=np.array(w['train_scale'])
        assert len(d['potential'])==len(y)
        result={};out[mode]=result
        for regime in variants:
            k=2 if regime=='single' else 3
            th=w['thresholds'][regime];fixed_action=w['fixed'][regime]
            r={};result[regime]=r
            r['budget']={}
            for pct in ['0','25','50','75','100']:
                pred,action,checked,unverified,take=policy(d,k,th[pct])
                counts=np.bincount(action,minlength=k+1).tolist()
                call=(np.asarray(action)!=0).mean()
                s=summary(y,pred)
                s.update(counts=counts,call_rate=roundf(call,6),extra_samples_mean=roundf((action==3).mean()*3072,3),
                    random_matched_mae=same_mix(y,checked,counts),risk=roundf(utility_loss(y,pred,scale).mean(),7))
                if tag.startswith('sim'):
                    prior,_,_,_,_=policy(d,k,th[pct],True)
                    s.update(causal_mae=summary(y,prior)['mae'])
                r['budget'][pct]=s
            pred,action,checked,raw,accept=policy(d,k,th['50'])
            pred0=checked[:,0];base=d['potential']
            r.update(unverified=summary(y,raw),after_vs_before=paired(y,pred0,pred),
                after_vs_unverified=paired(y,raw,pred),dev_best_fixed=A[fixed_action],
                fixed_raw={A[i]:summary(y,base[:,i]) for i in range(k+1)},
                fixed_checked={A[i]:summary(y,checked[:,i]) for i in range(k+1)})
            cnts=r['budget']['50']['counts']
            fixed_cnt=[cnts[0]]+[0]*k;fixed_cnt[fixed_action]=sum(cnts[1:])
            r['random_dev_fixed_at_same_count']=same_mix(y,checked,fixed_cnt)
            r['gate_changes']=int(np.sum(np.any(abs(pred-raw)>1.e-7,axis=1)))
            # Oracle is diagnostic only. It uses test labels and cannot be called by serve.py.
            oracle_mae=np.min(abs(checked[:,:,0]-y[:,0,None]),axis=1).mean()
            r['unattainable_sym_oracle_mae']=roundf(oracle_mae)
            if mode=='fusion':
                for name,alternative in [('before',pred0),('unchecked',raw),('v3neutral',q)]:
                    if tag!='b210':r['paired_mae_reduction_CI95_'+name]=bootstrap(y,alternative,pred,z['group'])
                if tag=='b210':
                    r['rate_strata']={str(roundf(t,6)):dict(n=int(np.sum(y[:,0]==t)),mean=summary(y[y[:,0]==t],pred[y[:,0]==t])['mae'],
                                                    calls=int(np.sum(action[y[:,0]==t]>0))) for t in np.unique(y[:,0])}
                if tag.startswith('sim'):
                    _,_,pc,_,_=policy(d,k,th['50'],True)
                    r['always_causal_calibration']=summary(y,pc[:,2])
                with (R/'results'/(tag+'_'+regime+'_traces.csv')).open('w',newline='') as f:
                    wr=csv.writer(f)
                    wr.writerow(['id','action','extra_samples']+[m+'_'+a for m in ('truth','qwen','before','proposed','final','accepted') for a in FIELDS]+['valid_rolloff']+['predicted_gain_'+s for s in A[1:k+1]])
                    for i,j in enumerate(action):
                        flags=accept[i,j-1].astype(int) if j else np.zeros(4,int)
                        wr.writerow([i,A[j],int(j==3)*3072,*y[i,:4],*q[i],*pred0[i],*raw[i],*pred[i],*flags,y[i,4],*d['value'][i,:k]])
    return out
def main():
    assert (R/'config/frozen_manifest.json').exists()
    report={}
    for name in ('source_dev','sim_dev','archive','source_hold','sim_hold','b210'):
        report[name]=metrics(name)
        print(name,report[name]['fusion']['single']['budget']['50']['mae'])
    (R/'results/metrics.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    print('COMMITTED')
if __name__=='__main__':main()

