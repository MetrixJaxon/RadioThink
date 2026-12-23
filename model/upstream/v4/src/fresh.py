"""New post-freeze T3 replication with the second generator, strictly disjoint device seeds."""
import numpy as np,json,time,os,sys,hashlib
from pathlib import Path
import challenge as ch
from concurrent.futures import ProcessPoolExecutor
from score import summary,bootstrap,paired
R=Path(__file__).resolve().parents[1];F=R/'refined';H=R/'replication';N=64;G=64
ch.SEED=293481053
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def check():
    spec=json.loads((H/'protocol.json').read_text())
    for k,h in spec['files'].items():assert sha(R/k)==h,k
    return spec
def generate():
    for name in ('stage','artifacts','results'):(H/name).mkdir(parents=True,exist_ok=True)
    prior=json.loads((F/'config/frozen.json').read_text())['files']
    for k,h in prior.items():assert sha(R/k)==h
    for name in ['src/fresh.py','src/challenge.py','src/score.py','refined/config/frozen.json','guarded/weights/policy_fusion/complete.json']:
        prior[name]=sha(R/name)
    plan=dict(files=prior,seed=ch.SEED,groups=G,n_per_group=N,design='Final replication on new seeds of the previous analytical simulator. Same distribution family, separately generated. No tuning. No hardware independence implied.',
         main='Normalized T3 symbol-rate MAE, v4 spectral with full frozen v3 and fixed dev-50 threshold. Report other parameters and same-call random comparator. Secondary no-Qwen branch, paired intervals by virtual receiver.',time=time.time())
    with (H/'protocol.json').open('x') as f:json.dump(plan,f,indent=2)
    with ProcessPoolExecutor(16) as pool:
        rows=list(pool.map(ch.frame,[(j,3) for j in range(G)]))
    x,y,info,ref=[np.concatenate(q) for q in zip(*rows)]
    assert np.isfinite(x).all()
    with (H/'stage/x.npy').open('xb') as u:np.save(u,x[:,0])
    with (H/'stage/target.npz').open('xb') as u:np.savez(u,y=y,group=info[:,2],regime=info[:,1])
    print('COMMITTED',len(x),sha(H/'stage/x.npy'))
def predict(rank):
    from edge_live import RadioThinkSpectral
    from v3_bridge import first_pass
    from serve import normalize
    check()
    nets={k:RadioThinkSpectral(mode=k) for k in ('fusion','physics')}
    x=np.load(H/'stage/x.npy',mmap_mode='r')
    for j in range(rank,G,16):
        dest=H/'artifacts'/('shard_%02d.npz'%j)
        if dest.exists():continue
        v=x[j*N:j*N+N]
        q=first_pass(nets['fusion'].model.llm,normalize(v))
        result={'v3':q['qpred']}
        for k,m in nets.items():
            for b in (0,50,100):
                tag=k+str(b)
                u=m.predict(v,budget=b,v3_cache=q if k=='fusion' else None)
                result[tag]=u['pred'];result[tag+'_act']=u['action'];result[tag+'_previous']=u['before_spectral']
                assert np.isfinite(u['pred']).all() and not u['new_samples'].any()
                if b==0:assert not u['action'].any()
                if b==100:assert np.all(u['action']>0)
        with dest.with_suffix('.tmp').open('wb') as h:np.savez_compressed(h,**result)
        dest.with_suffix('.tmp').replace(dest)
        print('complete',j)
    print('DONE')
def score():
    check();blocks=[]
    for i in range(G):
        with np.load(H/'artifacts'/('shard_%02d.npz'%i)) as v:blocks.append(dict(v))
    a={k:np.concatenate([p[k] for p in blocks]) for k in blocks[0]}
    q=np.load(H/'stage/target.npz');y=q['y'];g=q['group']
    result={}
    for idx,name in enumerate(('flat','multipath','chirp','matched_impulsive','all')):
        use=(q['regime']==idx) if idx<4 else np.ones(len(y),bool)
        t=y[use];group=g[use]
        res=dict(n=len(t),n_devices=len(np.unique(group)),v3=summary(t,a['v3'][use]))
        for m in ('fusion','physics'):
            pred=a[m+'50'][use];init=a[m+'0'][use];always=a[m+'100'][use]
            raw=a[m+'50_previous'][use];d=a[m+'50_act'][use]
            assert np.allclose(pred,np.where((d>0)[:,None],always,init),atol=8.e-5,rtol=1.e-4)
            p=float(np.mean(d>0))
            matched=(1-p)*np.asarray(summary(t,init)['mae'])+p*np.asarray(summary(t,always)['mae'])
            res[m]=dict(adaptive=summary(t,pred),before_spectral=summary(t,raw),first=summary(t,init),always=summary(t,always),
                counts=np.bincount(d,minlength=3).tolist(),matched_random_mae=matched.tolist(),
                ci95_vs_initial=bootstrap(t,init,pred,group),ci95_vs_v3=bootstrap(t,a['v3'][use],pred,group),
                ci95_vs_before_spectral=bootstrap(t,raw,pred,group),paired=paired(t,init,pred))
        result[name]=res
        print(name,res['fusion']['adaptive']['mae'],res['fusion']['counts'])
    (H/'results/metrics.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    print('PASS')
if __name__=='__main__':
    if sys.argv[1]=='generate':generate()
    elif sys.argv[1]=='score':score()
    else:predict(int(sys.argv[1]))
