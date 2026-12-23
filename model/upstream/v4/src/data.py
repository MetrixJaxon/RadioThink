"""Feature layout and training boundaries. Live and replay use the same state builder."""
from pathlib import Path
import os, numpy as np, json, math
import physics
R=Path(__file__).resolve().parents[1]
S=R/'stage'
TRAIN=['source_train','sim_train']; DEV=['source_dev','sim_dev']; TEST=['archive','source_hold','sim_hold','b210']
NAMES=('sym_rate','snr_db','rolloff','cfo_fine')
GROUPS=('base','cycle','calibrate','time','posterior','hidden')
WIDTH=(225,91,227,273,168,2560)
CUT=np.cumsum([0]+list(WIDTH)).tolist()
COL={name:slice(CUT[j],CUT[j+1]) for j,name in enumerate(GROUPS)}
ACTIONS=physics.ACTIONS
def posterior(q):
    p=q['qprob'].astype('f4');p/=p.sum(2,keepdims=True).clip(1.e-6)
    v=np.linspace(0,1,256,dtype='f4')
    mu=(p*v).sum(2)
    sigma=np.sqrt(np.maximum((p*(v**2)).sum(2)-mu**2,0))
    h=-(p*np.log(p.clip(min=1.e-8))).sum(2)
    top=np.sort(p,axis=2)[:,:,-2:]
    stats=physics.cat(q['qpred'],q['ok'],sigma,h,mu,top[:,:,1],top[:,:,1]-top[:,:,0],p.argmax(2)/255.,
                      (p[:,:,1:]*p[:,:,:-1]).sum(2),np.sum(p**2,2))
    return physics.cat(stats,p.reshape(len(p),4,32,8).sum(-1))
def pack_views(r,q):
    n=len(q['qpred'])
    a=np.zeros((n,CUT[-1]),dtype='f4')
    for k in ('base','cycle','calibrate','time'):
        if k in r:a[:,COL[k]]=r[k]
    a[:,COL['posterior']]=posterior(q)
    a[:,COL['hidden']]=q['qhidden']
    assert np.isfinite(a).all()
    return a
def pack_set(tag):
    assert tag in TRAIN+DEV+TEST
    out=S/'packed';out.mkdir(exist_ok=True)
    if (out/(tag+'.json')).exists():return
    with np.load(S/'tools'/(tag+'.npz'),allow_pickle=False) as p, np.load(S/'merged'/(tag+'.npz'),allow_pickle=False) as q:
        d={k:p[k] for k in GROUPS[:4] if k in p.files}
        z={k:q[k] for k in ['qprob','ok','qpred','qhidden']}
        n=len(z['qpred'])
        tmp=out/(tag+'_x.part')
        x=np.lib.format.open_memmap(tmp,mode='w+',dtype=np.float32,shape=(n,CUT[-1]))
        for i in range(0,n,2048):
            stop=i+2048
            x[i:stop]=pack_views({k:v[i:stop] for k,v in d.items()},{k:v[i:stop] for k,v in z.items()})
        x.flush();del x
        tmp.replace(out/(tag+'_x.npy'))
        if 'causal' in p.files:np.save(out/(tag+'_causal.npy'),p['causal'])
    if tag in TRAIN+DEV:
        with np.load(S/'meta'/(tag+'.npz'),allow_pickle=False) as z:
            y=z['y'];g=z['group'].astype('int64')
            assert len(g)==len(y)==n and np.all(np.isfinite(y))
            group,idx=np.unique(g,return_inverse=True)
            rg=np.random.default_rng(278111+(1 if tag.startswith('sim') else 0))
            # Whole source parameter groups and whole virtual receivers stay intact.
            part=rg.permutation(len(group))[idx]%6
            np.savez(out/(tag+'_supervision.npz'),y=y,g=g,part=part)
    (out/(tag+'.json')).write_text(json.dumps(dict(n=n,tag=tag,width=CUT[-1])))
    print(tag,n,'packed',flush=True)
def merged_train(holdout=False,base=None):
    d=S/'packed' if base is None else Path(base)
    splits=DEV if holdout else TRAIN
    labels=[];parts=[];env=[];xp=[]
    for a in splits:
        x=np.load(d/(a+'_x.npy'),mmap_mode='r')
        with np.load(d/(a+'_supervision.npz')) as y:
            labels.append(y['y']); parts.append(y['part']);env.append(np.full(len(x),int(a.startswith('sim'))))
        xp.append(x)
    return tuple(np.concatenate(l,axis=0) for l in (xp,labels,parts,env))
if __name__=='__main__':
    import sys,time
    for _ in range(600):
        for tag in DEV+TRAIN+TEST:
            if (S/'tools'/(tag+'.npz')).exists() and (S/'merged'/(tag+'.npz')).exists():pack_set(tag)
        if all((S/'packed'/(tag+'.json')).exists() for tag in TRAIN+DEV+TEST):break
        time.sleep(5)
    else:raise TimeoutError('missing panel')
    print('COMMITTED')

