"""Precompute counterfactual actions without labels. Live inference is lazy (serve.py)."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import json,sys,time,os,hashlib
import numpy as np
import physics as ph
R=Path(__file__).resolve().parents[1]
D=R/'stage';W=D/'tools';W.mkdir(exist_ok=True)
def shard(arg):
    name,start=arg
    x=np.load(D/'iq'/(name+'.npy'),mmap_mode='r')
    x=x[start:start+96]
    rec=ph.all_views(x)
    if name.startswith('sim_'):
        # Reconstruct each causal state entirely from its past, not the rest of a batch.
        org=np.load(D/'iq'/(name+'.npy'),mmap_mode='r')
        pre=[]
        for g in range(start//128,(start+len(x)-1)//128+1):
            zz=ph.as_complex(org[g*128:min((g+1)*128,start+len(x)),0])
            pre.append(ph.online_priors(zz)[max(0,start-g*128):])
        rec['causal']=ph.cal_view(x[:,0],np.concatenate(pre))
    return rec
def main():
    rows={}
    with ProcessPoolExecutor(max_workers=int(os.getenv('NPHYS','24'))) as ex:
        for name in sys.argv[1:]:
            t=time.time()
            x=np.load(D/'iq'/(name+'.npy'),mmap_mode='r')
            print(name,len(x))
            l=list(ex.map(shard,[(name,i) for i in range(0,len(x),96)]))
            features={k:np.concatenate([r[k] for r in l]) for k in l[0]}
            assert all(len(q)==len(x) and np.isfinite(q).all() for q in features.values())
            rows[name]={k:v.shape for k,v in features.items()}
            with (W/(name+'.part')).open('wb') as f:np.savez(f,**features)
            (W/(name+'.part')).replace(W/(name+'.npz'))
            print('COMMITTED',name,rows[name],round(time.time()-t,1),flush=True)
            del l,features
    print('ALL DONE')
if __name__=='__main__':main()

