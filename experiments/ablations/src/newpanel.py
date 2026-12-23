"""Post-seal analytical simulation. Never used for training or model selection."""
from ledger41 import *
from concurrent.futures import ProcessPoolExecutor
import challenge as ch
def worker(arg):
    group,t,seed=arg
    # Repeat the original four regimes with independent seeds, keeping
    # 16 receivers per regime per block. Group numbers remain unique.
    ch.SEED=seed+64*(group//64)
    x,y,info,ref=ch.frame((group%64,t))
    info[:,2]=group
    return x,y,info,ref
def synthesis(t):
    spec=check(t,True)
    root=evaldir(t)
    with ProcessPoolExecutor(14) as ex:
        rows=ex.map(worker,[(g,t,spec['replication_seed']) for g in range(spec['groups'])])
        x,y,info,ref=[np.concatenate(a) for a in zip(*rows)]
    assert len(x)==spec['groups']*64 and np.isfinite(x).all() and np.isfinite(y).all()
    assert len(np.unique(info[:,2]))==spec['groups']
    assert np.array_equal(np.bincount(info[:,1]),np.full(4,len(x)//4))
    if t==4:x=x[:,0]
    # Check exact overlap with every v4 training record under the previous FP16 convention.
    def keys(arr):
        for r in arr.reshape(-1,2,1024):
            u=r.astype('<f2')
            u[u==0]=0
            yield hashlib.sha256(u.tobytes()).digest()
    test=set(keys(x));assert len(test)==len(x)*(4 if t==3 else 1)
    if t==3:
        for tag in TRAIN+DEV+EVAL:
            for k in keys(np.load(V/'stage/iq'/(tag+'.npy'),mmap_mode='r')):
                assert k not in test
    else:
        for tag in ['train','dev','hold','archive','b210']:
            for k in keys(np.load(V/'stage/t4'/(tag+'_input.npz'))['iq']):assert k not in test
    with (root/'new_iq.npy').open('xb') as f:np.save(f,x)
    with (root/'new_targets.npz').open('xb') as f:
        np.savez(f,y=y,group=info[:,2],regime=info[:,1],ref=ref)
    dump(root/'replication.json',dict(seal=sha(dest(t)),seed=spec['replication_seed'],receivers=spec['groups'],n=len(x),
             counts=np.bincount(info[:,1]).tolist(),iq_hash=sha(root/'new_iq.npy'),label_hash=sha(root/'new_targets.npz'),exact_iq_overlaps=0),exclusive=True)
    print('GENERATED',t,len(x))
def signals(t,tag):
    # Inference path deliberately has no target/label parameter.
    assert tag in (E3 if t==3 else E4)
    if tag=='new%d'%t:
        root=evaldir(t)
        c=json.loads((root/'replication.json').read_text())
        assert c['seal']==sha(dest(t)) and c['iq_hash']==sha(root/'new_iq.npy')
        return np.load(root/'new_iq.npy',mmap_mode='r')
    if t==3:return np.load(V/'stage/iq'/(tag+'.npy'),mmap_mode='r')
    return np.load(V/'stage/t4'/(tag+'_input.npz'))['iq']
if __name__=='__main__':synthesis(int(sys.argv[1]))
