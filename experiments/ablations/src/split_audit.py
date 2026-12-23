"""Check exact waveform reuse between the alignment pool and proposed evaluation panels.
Strong identifier is the complete 2 x 1024 waveform at pool precision. Also report a normalized check.
"""
from defs41 import *
P=Path(os.environ['RT_RUN_DIR'])
pool=np.load(P/'cache/fovea_iq_pool.npy',mmap_mode='r')
def fingerprints(arr):
    a=[];b=[]
    for ix in range(0,len(arr),1024):
        x=np.array(arr[ix:ix+1024],dtype='f4')
        assert x.shape[1:]==(2,1024) and np.isfinite(x).all()
        z=x/np.sqrt(np.maximum(1e-12,(x*x).mean(axis=(1,2),keepdims=True)))
        for vec in x.astype('f2'):a.append(hashlib.sha256(vec.tobytes()).digest())
        # Near matches need verification, never treated as independent observations.
        for vec in np.rint(z[:,:,:].reshape(len(z),-1)[:,::31]*8).astype('i2'):b.append(hashlib.sha256(vec.tobytes()).digest())
    return a,b
d={};out={}
p,q=fingerprints(pool);ep,eq=set(p),set(q)
print('pool',pool.dtype,len(pool),len(ep),len(eq))
for tag in [1,3,4,5,30,40]:
    r=P/'val_panels'
    if tag in [1,5]:
        f=r/('task1_hierarchy_panel.npz' if tag==1 else 'task5_adjudication_panel.npz')
        arr=np.load(f);sel=np.flatnonzero(arr['role']==1);x=arr['iq'][sel];y=arr['family_id' if tag==1 else 'label'][sel]
    elif tag in [3,4]:
        f=r/'task3_4_param_recovery_panel.npz';arr=np.load(f)
        x=arr['cspb_eval_iq' if tag==3 else 'bridge_eval_cor_iq']
        y=np.zeros(len(x),int)
    else:
        f=V/'stage'/('iq/b210.npy' if tag==30 else 't4/b210_input.npz')
        x=np.load(f)[:,0] if tag==30 else np.load(f)['iq']
        y=np.zeros(len(x),int)
    a,b=fingerprints(x)
    hit=np.array([k in ep for k in a]);norm=np.array([k in eq for k in b])
    seen=set()
    ok=[]
    for i,(v,w) in enumerate(zip(a,b)):
        if not hit[i] and not norm[i] and v not in seen:ok.append(i)
        seen.add(v)
    mask=np.asarray(ok,dtype=np.int64);d['t%d'%tag]=mask
    out[str(tag)]=dict(total=len(x),exact=int(hit.sum()),similar=int(norm.sum()),unique=len(set(a)),retained=len(ok),hash=sha(f),labels=[(int(j),int((y[mask]==j).sum())) for j in np.unique(y)])
    print(tag,out[str(tag)])
save(R/'tests/align_valid.npz',**d)
dump(R/'tests/align_valid.json',dict(pool_hash=sha(P/'cache/fovea_iq_pool.npy'),panels=out,index=sha(R/'tests/align_valid.npz')))
