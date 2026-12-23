"""Export only the locked reference predictions and deterministic scoring inputs. CPU, no fitting."""
from score41 import target,signals
from metrics41 import *
from ledger41 import E3,E4,seeds
from t4phy41 import K,J
source=Path((R/'config/source41').read_text().strip())
out=R/'result'/'ref'
out.mkdir(exist_ok=True)
def read(f):return json.loads(f.read_text())
assert K==7 and J==16
for t,tags in [(3,E3),(4,E4)]:
    orig=source/'artifacts'/f'eval{t}'
    thresholds=read(source/'results'/f't{t}'/'thresholds.json')
    keep={k:v for k,v in thresholds.items() if any(k.startswith(f't{t}_'+a) for a in ['lora','frozen','head','grpo','pair'])}
    dump(out/f't{t}_dev.json',keep)
    for tag in tags:
        truth,grp,reg=target(t,tag)
        y=truth if t==3 else np.column_stack([truth[0],truth[1],truth[3]])
        base=dict(y=y,group=grp)
        if reg is not None:base['regime']=reg
        with np.load(orig/(tag+'_paired.npz')) as z:
            assert np.array_equal(z['target'],y) and np.array_equal(z['group'],grp)
        obs=np.load(orig/(tag+'_obs.npz'))
        if t==4:
            base.update(iq=signals(4,tag),ref=truth[2],cand=obs['cand'])
        else:
            base.update(anchor=obs['z'][:,:,:4])
        save(out/f't{t}_{tag}.npz',**base)
        for s in seeds(t):
            for arm in ['lora','frozen']:
                k=f't{t}_{arm}{s}'
                fn=orig/(k+'_'+tag+'.npz')
                rec=read(orig/(k+'.json'))['panels'][tag]
                assert rec['hash']==sha(fn)
                save(out/(k+'_'+tag+'.npz'),**dict(np.load(fn)))
        print(t,tag,len(y),len(np.unique(grp)),flush=True)
dump(out/'verified.json',{f.name:sha(f) for f in sorted(out.iterdir()) if f.suffix in ('.json','.npz') and f.name!='verified.json'})
