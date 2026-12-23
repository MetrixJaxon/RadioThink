"""v4b was designed after v4a inspection. Keep both for a transparent comparison."""
from pathlib import Path
import json,hashlib,numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from frequency import R,BANDS,load_t4,bw_features
from t4_train import D,W,inputs,evidence,utility,export
from carrier_guard import CarrierGuard
def train():
    x,a,b=inputs('train')
    y=np.load(D/'train_targets.npz')
    _,i=np.unique(y['group'],return_inverse=True)
    f=np.random.default_rng(1821).permutation(i.max()+1)[i]%4
    keep=f<2;x=x[keep];a=a[keep];v,c=evidence(x,a)
    ref=y['ref'][keep];fc=y['fc'][keep];scores=[]
    for j in range(len(BANDS)):
        u=utility(x,ref,c[:,j],a[:,1])
        scores.append(np.column_stack([u,abs(c[:,j]-fc)*64]))
    scores=np.stack(scores,axis=1)
    model=ExtraTreesRegressor(n_estimators=128,random_state=345,n_jobs=10,max_depth=15,max_features=.8,min_samples_leaf=12)
    model.fit(v,scores.reshape(len(x),-1))
    export(model,W/'guard.npz',v[:512])
    h=hashlib.sha256((W/'guard.npz').read_bytes()).hexdigest()
    (W/'guard.json').write_text(json.dumps(dict(n=len(x),sha256=h,domain='v4b exploratory after v4a evaluation',phase_limit_radians=float(np.pi),min_predicted_global=.45)))
    print('FROZEN',h)
def eval_one(name):
    m=load_t4();guard=CarrierGuard()
    th=json.loads((W/'policy.json').read_text())['thresholds']
    x,a,b=inputs(name); v,c=evidence(x,a)
    chosen=guard.choose(v,c)
    final=c[np.arange(len(x)),chosen]
    value=m['query'].predict(v)
    revise=m['accept'].predict(bw_features(a,b,v))>0
    zz=np.load(D/(name.replace('raw_','')+'_targets.npz'))
    s0=utility(x,zz['ref'],final,a[:,1]);s1=utility(x,zz['ref'],final,b[:,1])
    delta=abs(final-zz['fc'])
    results={'n':len(x),'candidates':np.bincount(chosen,minlength=len(BANDS)).tolist(),
       'fc_mae':float(delta.mean()),'fc_mae_khz':float(np.mean(delta*zz['fs'])/1000) if np.all(zz['fs']>0) else None}
    for k in ('0','25','50','75','100'):
        act=value>th[k];valid=act&revise
        corr=np.where(valid[:,None],s1,s0)
        bw=np.where(valid,b[:,1],a[:,1])
        results[k]={'calls':int(act.sum()),'adopted':int(valid.sum()),'rho64':float(corr[:,0].mean()),
           'rho1024':float(corr[:,1].mean()),'bw_mae':float(abs(bw-zz['bw']).mean()),
           'random_rho64':float((s0[:,0]+(s1[:,0]-s0[:,0])*revise*act.mean()).mean())}
        if k=='50':
            np.savez_compressed(R/'artifacts/predictions'/('guard_t4_'+name+'.npz'),fc=final,bw=bw,act=act,adopted=valid,method=chosen,corr=corr)
    return results
if __name__=='__main__':
    if not (W/'guard.json').exists():train()
    res={}
    for tag in ('dev','hold','archive','b210','raw_archive','raw_b210'):
        res[tag]=eval_one(tag);print(tag,res[tag]['fc_mae_khz'],res[tag]['50'])
    (R/'results/frequency_guard.json').write_text(json.dumps(res,indent=2))
    print('COMMITTED')

