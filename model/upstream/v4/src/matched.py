"""Post hoc same-tool-count and paired error checks. Each ranking is label-free.
Matching is offline; the deployed router continues to use frozen validation thresholds.
"""
import numpy as np,json
from pathlib import Path
from score import policy,summary,bootstrap
R=Path(__file__).resolve().parents[1];B=R/'guarded';F=R/'refined'
def load(tag,m):
    if tag=='challenge':
        rows=[]
        for f in sorted((R/'challenge/artifacts').glob('t3_*.npz')):
            with np.load(f) as q:rows.append({k[len(m):]:q[k] for k in q.files if k.startswith(m)})
        d={k:np.concatenate([p[k] for p in rows]) for k in rows[0]}
    else:d=dict(np.load(B/'artifacts/predictions'/(m+'_'+tag+'.npz')))
    with np.load(F/'artifacts'/(m+'_'+tag+'.npz')) as t:
        n=len(d['value']);thr=json.loads((B/'weights'/('policy_'+m)/'complete.json').read_text())['thresholds']['single']['50']
        _,a,c,_,_=policy(d,2,thr)
        coeff=json.loads((F/'config/frozen.json').read_text())['weights'][m]
        for j,name in enumerate(('base','cycle')):c[:,j]+=np.asarray(coeff[name])*(t[name]-c[:,j])
    return d['value'][:,:2],a,c.astype(float)
def paired(y,a,b,g):
    # Positive means lower absolute error from b. Preserve aligned group membership.
    return dict(gain=(np.array(summary(y,a)['mae'])-np.array(summary(y,b)['mae'])).tolist(),ci95=bootstrap(y,a,b,g))
def run(tag):
    vf,af,f=load(tag,'fusion')
    vp,ap,p=load(tag,'physics')
    ix=np.arange(len(af))
    full=f[ix,af]
    k=np.count_nonzero(af)
    eligible=np.argsort(-vp.max(1),kind='stable')[:k]
    aa=np.zeros(len(ix),int);aa[eligible]=1+vp[eligible].argmax(1)
    baseline=p[ix,aa]
    # No target access until all action assignments have been built.
    z=np.load(R/'challenge/stage/y3.npz' if tag=='challenge' else R/'stage/meta'/(tag+'.npz'))
    y=z['y'].astype(float);g=z['group']
    if tag=='b210':
        sizes=json.loads((R/'config/frame_map.json').read_text())['h2a']
        g=np.repeat(np.arange(len(sizes)),sizes)
    assert np.count_nonzero(aa)==k
    probs=np.bincount(af,minlength=3)/len(af)
    # Expected absolute error per item if the observed action multiset were randomly permuted.
    rand=np.sum(probs[None,:,None]*np.abs(f-y[:,None,:4]),axis=1)
    # Synthetic comparison estimate with exactly that error. Never returned as a model output.
    expected=y[:,:4]+rand
    gain=paired(y,expected,full,g)
    idx=af>0
    return dict(n=len(af),groups=len(np.unique(g)),fusion_counts=np.bincount(af,minlength=3).tolist(),
        control_counts=np.bincount(aa,minlength=3).tolist(),control_at_frozen_threshold=np.bincount(ap,minlength=3).tolist(),
        adaptive=summary(y,full),noqwen_same_count=summary(y,baseline),
        gain_over_noqwen=paired(y,baseline,full,g),gain_over_random=gain,
        gain_over_first=paired(y,f[:,0],full,g),gain_over_always_cycle=paired(y,f[:,1],full,g),
        gain_on_selected=paired(y[idx],f[idx,0],full[idx],g[idx]))
if __name__=='__main__':
    data={k:run(k) for k in ('b210','archive','source_hold','sim_hold','stress_hold','challenge')}
    (F/'results/cost_matched.json').write_text(json.dumps(data,indent=2,allow_nan=False))
    for k,j in data.items():print(k,j['fusion_counts'],j['control_counts'],j['gain_over_noqwen']['gain'][0],j['gain_over_random']['gain'][0])
    print('PASS')
