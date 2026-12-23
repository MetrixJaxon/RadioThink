"""Separate unlabeled input tapes from the supervised/evaluation material."""
import os, pathlib, hashlib, sys, json, time, zipfile, shutil
import numpy as np
R=pathlib.Path(__file__).resolve().parents[1]
S=R/'stage'
def pack(name):
    assert name in ('source_train','source_dev','source_hold','archive','b210','sim_train','sim_dev','sim_hold')
    source=S/(name+'.npz'); blank=S/'iq';blank.mkdir(exist_ok=True)
    dest=blank/(name+'.npy')
    meta=S/'meta';meta.mkdir(exist_ok=True)
    with zipfile.ZipFile(source) as z:
        for k in ('iq','rms'):
            d=dest if k=='iq' else blank/(name+'_rms.npy')
            with z.open(k+'.npy') as fp, d.with_suffix('.tmp').open('wb') as h:
                shutil.copyfileobj(fp,h,2**20)
            d.with_suffix('.tmp').replace(d)
    with np.load(source,allow_pickle=False) as z:
        with (meta/(name+'.npz')).open('wb') as f:np.savez(f,**{k:z[k] for k in z.files if k not in ['iq','rms']})
    dat=np.load(dest,mmap_mode='r')
    n=len(dat)
    assert dat.shape[2:]==(2,1024) and n>0 and dat.shape[1] in (1,4)
    for prefix in ([name,'raw_'+name] if name in ('archive','b210') else [name]):
        q=R/'control/queue'
        q.mkdir(parents=True,exist_ok=True)
        src=q/(prefix+'.tmp')
        src.write_text(json.dumps(dict(name=name,tag=prefix,n=n,views=dat.shape[1],dtype=str(dat.dtype),rms=prefix!=name,stride=512)))
        src.replace(q/(prefix+'.json'))
    print(name,n,dat.shape,flush=True)
if __name__=='__main__':
    for name in sys.argv[1:]:pack(name)

