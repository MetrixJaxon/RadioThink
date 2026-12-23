"""Offline action supervision for T4. All v4 fitting is source-side only."""
from frequency import *
from sklearn.ensemble import ExtraTreesRegressor
from concurrent.futures import ThreadPoolExecutor
import hashlib,json,time
D=R/'stage/t4';W=R/'weights/frequency';W.mkdir(exist_ok=True)
def inputs(name):
    raw=name.replace('raw_','')
    x=np.load(D/(raw+'_input.npz'))['iq']
    qa=[];qb=[]
    for start in range(0,len(x),64):
        with np.load(D/'q'/('%s_%06d.npz'%(name,start))) as f:
            qa.append(f['first']);qb.append(f['second'])
    a=np.concatenate(qa);b=np.concatenate(qb)
    assert len(a)==len(b)==len(x)
    return x,a,b
def export(net,p,example):
    trees=net.estimators_
    roots=np.cumsum([0]+[e.tree_.node_count for e in trees])[:-1]
    left=[];right=[];idx=[];cut=[];values=[]
    for r,t in zip(roots,trees):
        c=t.tree_
        left.extend(np.where(c.children_left<0,-1,r+c.children_left))
        right.extend(np.where(c.children_right<0,-1,r+c.children_right))
        idx.extend(c.feature);cut.extend(c.threshold);values.extend(c.value[:,:,0])
    np.savez_compressed(p,left=np.asarray(left,'i4'),right=np.asarray(right,'i4'),feature=np.asarray(idx,'i2'),
              cut=np.asarray(cut),value=np.asarray(values),roots=roots)
    pred=PortableForest(p).predict(example)
    assert np.allclose(pred,net.predict(example),rtol=1.e-7,atol=1.e-8)
def fit(label,x,y):
    seed={'center':178,'accept':349,'query':502}[label]
    net=ExtraTreesRegressor(n_estimators=112,max_features=.8,min_samples_leaf=11,max_depth=15,n_jobs=10,random_state=seed)
    assert np.isfinite(x).all() and np.isfinite(y).all()
    net.fit(x,y);export(net,W/(label+'.npz'),x[:700]);return net
def evidence(x,a):
    with ThreadPoolExecutor(8) as ex:
        outs=list(ex.map(lambda i:features(x[i:i+64],a[i:i+64]),range(0,len(x),64)))
    return tuple(np.concatenate(q) for q in zip(*outs))
def utility(x,ref,fc,bw):
    def score(i):
        s=slice(i,i+128)
        z=recover(x[s],fc[s],bw[s])
        return np.stack([rho(ref[s],z,64),rho(ref[s],z,1024)],1)
    with ThreadPoolExecutor(8) as ex:return np.concatenate(list(ex.map(score,range(0,len(x),128))))
def selector(net,v,c):
    a=net.predict(v).argmax(1)
    return c[np.arange(len(c)),a],a
def train():
    x,a,b=inputs('train');labels=np.load(D/'train_targets.npz');ref=labels['ref']
    g=labels['group']
    groups,ix=np.unique(g,return_inverse=True)
    rg=np.random.default_rng(1821);fold=rg.permutation(len(groups))[ix]%4
    fit_fc=fold<2;fit_a=fold==2;fit_q=fold==3
    print('T4 split',fit_fc.sum(),fit_a.sum(),fit_q.sum())
    v,c=evidence(x,a)
    # Isolate two questions: center selection judged by whole-window coherence;
    # cost of a second Qwen bandwidth estimate judged by local shape at a fixed center.
    score=[]
    for j,name in enumerate(BANDS):
        s=utility(x[fit_fc],ref[fit_fc],c[fit_fc,j],a[fit_fc,1])[:,1];score.append(s)
        print('carrier candidate',name,round(float(s.mean()),5))
    nets={}
    nets['center']=fit('center',v[fit_fc],np.stack(score,1))
    fc,ids=selector(nets['center'],v,c)
    s0=utility(x,ref,fc,a[:,1])[:,0];s1=utility(x,ref,fc,b[:,1])[:,0]
    revision=bw_features(a,b,v)
    nets['accept']=fit('accept',revision[fit_a],(s1-s0)[fit_a])
    meaningful=nets['accept'].predict(revision[fit_q])>0
    gain=np.where(meaningful,(s1-s0)[fit_q],0.)
    nets['query']=fit('query',v[fit_q],gain)
    dx,da,db=inputs('dev')
    dv,dc=evidence(dx,da)
    pri=nets['query'].predict(dv)
    thresholds={'0':1.e3,'25':max(0.,float(np.quantile(pri,.75))),'50':max(0.,float(np.quantile(pri,.5))),
                '75':max(0.,float(np.quantile(pri,.25))),'100':-1.e3}
    details=dict(scale='cycles per sample',candidate_names=BANDS,thresholds=thresholds,
           train_roles=[int(q.sum()) for q in (fit_fc,fit_a,fit_q)],dev_n=len(dx),
           weights={k:hashlib.sha256((W/(k+'.npz')).read_bytes()).hexdigest() for k in nets})
    (W/'policy.json').write_text(json.dumps(details,indent=2));print('FROZEN',details)
def assess(tag):
    x,a,b=inputs(tag);n=len(x)
    raw=tag.replace('raw_','')
    zz=np.load(D/(raw+'_targets.npz'))
    models=load_t4()
    v,c=evidence(x,a)
    fc,ids=selector(models['center'],v,c)
    th=json.loads((W/'policy.json').read_text())['thresholds']
    value=models['query'].predict(v)
    verify=models['accept'].predict(bw_features(a,b,v))
    # All target access is for scoring offline, after both decisions.
    truth=zz['fc'];fs=zz['fs'];ref=zz['ref']
    result={'n':n,'v3_relook_request':float(a[:,8].mean()),'carrier_counts':np.bincount(ids,minlength=len(BANDS)).tolist()}
    def measure(freq,bw):
        u=utility(x,ref,freq,bw)
        return dict(fc_mae=float(abs(freq-truth).mean()),fc_mae_khz=float((abs(freq-truth)*fs).mean()/1000) if np.all(fs>0) else None,
            bw_mae=float(abs(bw-zz['bw']).mean()),rho64=float(u[:,0].mean()),rho1024=float(u[:,1].mean()))
    result.update(first=measure(a[:,0],a[:,1]),legacy_neural=measure(b[:,0],b[:,1]),
        dsp_first_bw=measure(a[:,9],a[:,1]),legacy_system=measure(a[:,9],b[:,1]))
    s0=utility(x,ref,fc,a[:,1]);s1=utility(x,ref,fc,b[:,1])
    choices={}
    for pct in ('0','25','50','75','100'):
        ask=value>th[pct];accepted=ask&(verify>0)
        util=np.where(accepted[:,None],s1,s0)
        e=abs(fc-truth)
        choices[pct]=dict(calls=int(ask.sum()),updates=int(accepted.sum()),call_rate=float(ask.mean()),
            rho64=float(util[:,0].mean()),rho1024=float(util[:,1].mean()),
            unverified_rho64=float(np.where(ask,s1[:,0],s0[:,0]).mean()),
            random_same_calls_rho64=float((s0[:,0]+ask.mean()*(verify>0)*(s1[:,0]-s0[:,0])).mean()),
            bandwidth_mae=float(abs(np.where(accepted,b[:,1],a[:,1])-zz['bw']).mean()),
            fc_mae=float(e.mean()),fc_mae_khz=float((e*fs).mean()/1000) if np.all(fs>0) else None)
        if pct=='50':
            f=R/'artifacts/predictions'/('t4_'+tag+'.npz')
            np.savez_compressed(f,action=ask,accepted=accepted,fc=fc,bw=np.where(accepted,b[:,1],a[:,1]),
                    center_id=ids,raw_first=a,raw_second=b,selected=util,original=s0,revised=s1,query_value=value,accept_value=verify)
            strata={}
            for label,mask in [('exact_center',truth==0.),('near',(abs(truth)<.02)&(truth!=0)),('offset',abs(truth)>=.02)]:
                if np.any(mask):
                    strata[label]=dict(n=int(mask.sum()),call_fraction=float(ask[mask].mean()),update_fraction=float(accepted[mask].mean()),
                            local=float(util[mask,0].mean()),global_corr=float(util[mask,1].mean()))
            result['offset_strata']=strata
    result['v4']=choices
    return result
if __name__=='__main__':
    if not (W/'policy.json').is_file():train()
    report={}
    for tag in ('dev','hold','archive','b210','raw_archive','raw_b210'):
        report[tag]=assess(tag)
        print(tag,'v3',report[tag]['legacy_system'],'v4',report[tag]['v4']['50'])
    (R/'results/frequency.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    print('COMMITTED')

