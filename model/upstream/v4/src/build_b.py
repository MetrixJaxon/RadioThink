"""Materialize label-free views of possible future observations for supervised policy training."""
from pathlib import Path
import numpy as np,os,sys,time,json
from concurrent.futures import ProcessPoolExecutor
from data import R,S,pack_views,CUT
import adaptive_tools as at
from physics import as_complex,online_priors,welch_baseline
D=R/'guarded/stage'
def part(args):
    tag,start=args
    iq=np.load(S/'iq'/(tag+'.npy'),mmap_mode='r')
    x=iq[start:start+128]
    result=at.views(x)
    if tag.startswith(('sim_','stress_')):
        prior=online_priors(as_complex(x[:,0]))
        result['causal']=at.calibration(x[:,0],prior)
    if tag.startswith('stress_'):
        result['old_dsp']=welch_baseline(as_complex(x[:,0]))
    return result
def offline(tags):
    with ProcessPoolExecutor(int(os.environ.get('NPHYS','20'))) as ex:
        for tag in tags:
            t=time.time()
            x=np.load(S/'iq'/(tag+'.npy'),mmap_mode='r')
            chunks=list(ex.map(part,[(tag,i) for i in range(0,len(x),128)]))
            views={k:np.concatenate([j[k] for j in chunks]) for k in chunks[0]}
            assert all(np.isfinite(w).all() and len(w)==len(x) for w in views.values())
            o=D/'tools'/(tag+'.npz')
            with o.with_suffix('.part').open('wb') as h:np.savez(h,**views)
            o.with_suffix('.part').replace(o)
            print('views',tag,len(x),round(time.time()-t,1));del chunks,views
    print('COMMITTED')
def pack(tag):
    out=D/'packed'
    with np.load(D/'tools'/(tag+'.npz')) as p,np.load(S/'merged'/(tag+'.npz')) as q:
        d={k:p[k] for k in ('base','cycle','calibrate','time') if k in p}
        z={k:q[k] for k in ('qprob','ok','qpred','qhidden')}
        n=len(z['qpred'])
        xx=out/(tag+'_x.npy')
        tmp=xx.with_suffix('.part');mat=np.lib.format.open_memmap(tmp,mode='w+',dtype='f4',shape=(n,CUT[-1]))
        for i in range(0,n,2048):
            sl=slice(i,i+2048)
            mat[sl]=pack_views({k:v[sl] for k,v in d.items()},{k:v[sl] for k,v in z.items()})
        mat.flush();del mat;tmp.replace(xx)
        if 'causal' in p:np.save(out/(tag+'_causal.npy'),p['causal'])
    if tag.endswith(('_train','_dev')):
        with np.load(S/'meta'/(tag+'.npz')) as labels:
            y=labels['y'];g=labels['group'].astype('int64')
            if tag.startswith('stress_'):
                groups,ix=np.unique(g,return_inverse=True)
                part=np.random.default_rng(452707).permutation(len(groups))[ix]%6
            else:part=np.load(S/'packed'/(tag+'_supervision.npz'))['part']
            np.savez(out/(tag+'_supervision.npz'),y=y,g=g,part=part)
    (out/(tag+'.json')).write_text(json.dumps(dict(tag=tag,n=n)))
    print('packed',tag,n)
def iterate(tags):
    for t in range(500):
        for a in tags:
            if (D/'packed'/(a+'.json')).exists():continue
            if (S/'merged'/(a+'.npz')).exists() and (D/'tools'/(a+'.npz')).exists():pack(a)
        if all((D/'packed'/(a+'.json')).exists() for a in tags):break
        time.sleep(6)
    else:raise RuntimeError('incomplete features')
    print('COMMITTED')
if __name__=='__main__':
    tags=['source_dev','sim_dev','stress_dev','source_train','sim_train','stress_train','source_hold','sim_hold','stress_hold','archive','b210']
    if sys.argv[1]=='pack':iterate(tags)
    else:offline(tags)

