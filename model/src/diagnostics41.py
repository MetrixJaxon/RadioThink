"""Read-only analysis of committed results. No threshold, weight or selection updates.
Oracles consume labels. They are only diagnostic ceilings within a fixed set of views.
"""
from score41 import *
def mass(x):
    x=np.asarray(x)
    return dict(up=int(np.sum(x>1.e-10)),down=int(np.sum(x< -1.e-10)),
                same=int(np.sum(abs(x)<=1.e-10)),sum=float(np.sum(x)),gain=float(x.mean()) if len(x) else None)
def choice_diagnostics(h,k,key):
    # Compare with STOP on the very same fixed SFT estimate, then
    # inspect whether wrong rankings or weak observations bound returns.
    gains=(h.pot[k][:,:,0]-h.pot[k][:,:1,0])*DIRECTION[h.t][0]
    act=h.act[k][key];ids=h.ids;use=act>0
    chosen=gains[ids,act]
    mx=gains[:,1:].max(1)
    best=gains[ids,h.recs[k+'_top']]
    n=int(use.sum())
    order=np.argsort(-mx,kind='stable')
    oracle_fixed=mx[order[:n]].sum()/len(ids)
    oracle_cap=np.maximum(mx[order[:n]],0.).sum()/len(ids)
    fixed=chosen.mean()
    assert oracle_cap>=oracle_fixed-1.e-10 and oracle_fixed>=fixed-1.e-10
    actual=h.out[k][key];field=FIELDS[h.t][0]
    random_gain=(actual['random'][field]-h.out[k]['exact0'][field])*DIRECTION[h.t][0]
    assert abs(actual['vs_stop'][field]['gain']-fixed)<1.e-7
    assert abs(actual['vs_random'][field]['gain']-fixed+random_gain)<1.e-7
    # Keep the selected sample indices, replace the action taken there with
    # the strongest label-informed paid action (diagnostic ceiling only).
    actions={a:mass(chosen[act==i]) for i,a in enumerate((ACTIONS if h.t==3 else ['stop','recenter'])[:gains.shape[1]])}
    return dict(n=h.n,calls=n,used=mass(chosen[use]),missed=mass(mx[~use]),
        gain=fixed,random=random_gain,oracle_same_calls=float(oracle_fixed),oracle_at_most=float(oracle_cap),
        oracle_same_rows=float(mx[use].sum()/len(ids)),oracle_rank_only=float(np.sort(best)[::-1][:n].sum()/len(ids)),
        actions=actions)
def deployment_audit(h,k,baseline):
    # Deterministic deployment recalibrates the stop threshold on dev.
    # Report how the learned policy would behave at the original SFT
    # training price instead, without changing the actual model or results.
    meta=json.loads((W/k/'meta.json').read_text())
    v=h.recs[k+'_values']
    price=meta['stream_price' if v.shape[1]==3 else 'price']
    tau=meta['temperature']
    ans=dict(training_price=price,temperature=tau,dev_threshold=h.out[k]['operating']['threshold'])
    def probs(values):
        q=np.column_stack([np.zeros(len(values)),(values-price)/tau]).astype('f8')
        u=np.exp(q-q.max(1,keepdims=True));return u/u.sum(1,keepdims=True)
    ref=probs(h.recs[baseline+'_values'])
    pi=probs(v)
    ids=h.ids
    raw=np.where(v.max(1)>price,1+v.argmax(1),0)
    val=h.pot[k][ids,raw,0]
    ans.update(raw_greedy_calls=int((raw>0).sum()),raw_greedy_metric=float(val.mean()),
            calibrated_calls=h.out[k]['operating']['calls'],
            mean_probability_of_call=float((1.-pi[:,0]).mean()),
            reference_probability_of_call=float((1.-ref[:,0]).mean()),
            kl_to_sft=float((pi*(np.log(pi.clip(1.e-300))-np.log(ref.clip(1.e-300)))).sum(1).mean()),
            entropy=float(-(pi*np.log(pi.clip(1.e-300))).sum(1).mean()))
    return ans
def diagnostic(h,r):
    q={}
    for seed in seeds(h.t):
        for mark in ('lora','grpo','frozen','head','pair'):
            k='t%d_%s%d'%(h.t,mark,seed)
            for mode in ['operating','exact50']:
                for fld in FIELDS[h.t]:
                    assert r['models'][k][mode][fld]==h.out[k][mode][fld]
            q[k]={mode:choice_diagnostics(h,k,mode) for mode in ['operating','exact50']}
        d='t%d_lora%d'%(h.t,seed);e=d.replace('_lora','_grpo')
        for judge in [e,d.replace('_lora','_head')]:
            q[judge]['training_price_diagnostic']=deployment_audit(h,judge,d)
        # Compare improvements due only to policy reallocations.
        assert np.array_equal(h.preds[e],h.preds[d])
        for mode in ['operating','exact50']:
            old=h.act[d][mode];new=h.act[e][mode]
            dx=(h.chosen[e][mode][:,0]-h.chosen[d][mode][:,0])*DIRECTION[h.t][0]
            assert np.all(dx[new==old]==0)
            switch={f'{a}to{b}':mass(dx[(old==a)&(new==b)]) for a in range(h.pot[d].shape[1]) for b in range(h.pot[e].shape[1]) if a!=b}
            q[e][mode]['switch']=switch
    return q
def psd(x):
    u=x[:,0]+1j*x[:,1]
    p=np.mean([abs(np.fft.fft(u[:,i:i+256]*np.hanning(256),axis=1))**2 for i in range(0,769,128)],0)
    p=np.fft.fftshift(p,axes=1)
    db=10.*np.log10(np.maximum(p,1.e-12)/np.maximum(p.max(1,keepdims=True),1.e-12))
    return np.rint(db.clip(-50.,0.)*10).astype('i4')
def phasors(x,y,p,mm):
    rec=recover(x,p[:,0],p[:,1])
    a=y[:,0].astype('f8')+1j*y[:,1];b=rec[:,0].astype('f8')+1j*rec[:,1]
    z=(a*b.conj()).reshape(len(a),16,64).sum(2)
    z/=np.maximum(np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1),1.e-24)[:,None]
    assert np.allclose(abs(z.sum(1)),mm[:,0],atol=1.e-10)
    assert np.allclose(abs(z).sum(1),mm[:,1],atol=1.e-10)
    return np.rint(np.stack((z.real,z.imag),2)*100000).astype('i4')
def numrow(x):
    return [[float(f'{a:.9g}') if np.isfinite(a) else None for a in row] for row in x]
def replay(h,y):
    t=h.t;tag='b210'
    x=signals(t,tag)
    if t==3:x=x[:,0]
    else:ref=target(4,tag)[0][2]
    assert len(x)==len(y)==h.n==360
    result=dict(n=h.n,frames=h.groups.tolist(),y=numrow(y),psd_tenths=psd(x).tolist(),models={},phase={})
    for k in ['v4']+['t%d_%s%d'%(t,mark,s) for s in seeds(t) for mark in ['lora','frozen','grpo']]:
        for skip in ([False,True] if 'lora' in k else [False]):
            mode='exact0' if skip else 'operating'
            name=k if not skip else k.replace('_lora','_stop')
            act=h.act[k][mode]
            pred=h.preds[k][h.ids,act]
            mm=h.chosen[k][mode]
            result['models'][name]=numrow(np.column_stack((act,pred,mm)))
            if t==4:result['phase'][name]=phasors(x,ref,pred,mm).tolist()
    dump(R/'results'/('replay%d.json'%t),result)
def main(t):
    checks(t)
    root=R/'results'/('t%d'%t)
    vr=json.loads((root/'verified.json').read_text())
    assert vr['seal']==sha(dest(t))
    for file,val in vr['files'].items():assert sha(root/file)==val
    th=threshold(t);results={}
    for tag in E3 if t==3 else E4:
        ctrl,obs,models=readouts(t,tag)
        for stream in ([False,True] if t==3 and tag!='b210' else [False]):
            h,y=task3(tag,ctrl,obs,models,th,stream) if t==3 else task4(tag,ctrl,obs,models,th)
            key=tag+('_stream' if stream else '')
            r=json.loads((root/(key+'.json')).read_text())
            results[key]=diagnostic(h,r)
            if tag=='b210':replay(h,y)
            print('CHECK',key,h.n)
    dump(R/'results'/('diagnostics%d.json'%t),dict(inputs=sha(root/'verified.json'),panels=results,
         scope='After scoring. Exact oracle values require labels and are not deployable or used to train.'))
    print('VERIFIED',t)
if __name__=='__main__':main(int(sys.argv[1]))
