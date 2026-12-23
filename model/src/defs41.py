"""Shared T3 protocol and checks. Never derive features from targets."""
from pathlib import Path
import numpy as np, json, os, hashlib, time
R=Path(__file__).resolve().parents[1]
V=Path(os.environ.get("RT4",R.parent/"radiothink_v4_20261217T0458Z"))
B=V/'guarded'
A=R/'artifacts'
W=R/'weights'
TAGS=('source','sim','stress')
TRAIN=[k+'_train' for k in TAGS]
DEV=[k+'_dev' for k in TAGS]
EVAL=['archive','source_hold','sim_hold','stress_hold','b210']
NAMES=['sym_rate','snr_db','rolloff','cfo_fine']
ACTIONS=['stop','cycle','calibrate','time']
SCALE=np.array(json.loads((B/'weights/policy_physics/complete.json').read_text())['train_scale'],'f4')
def sha(f):
    h=hashlib.sha256()
    with open(f,'rb') as fp:
        for b in iter(lambda:fp.read(2**20),b''):h.update(b)
    return h.hexdigest()
def dump(f,x,exclusive=False):
    s=json.dumps(x,indent=2,allow_nan=False,ensure_ascii=False)+'\n'
    if exclusive:
        with open(f,'x') as out:out.write(s)
    else:
        f=Path(f);tmp=f.with_suffix('.tmp');tmp.write_text(s);tmp.replace(f)
def save(f,**kw):
    f=Path(f);tmp=f.with_suffix('.tmp')
    with tmp.open('wb') as h:np.savez(h,**kw)
    tmp.replace(f)
def sup(tag):
    assert tag in TRAIN+DEV,tag
    with np.load(B/'stage/packed'/(tag+'_supervision.npz')) as z:
        return z['y'].astype('f4'),z['part'].astype('i8')%3,z['g']
def features(tag):
    assert tag in TRAIN+DEV
    return np.ascontiguousarray(np.load(B/'stage/packed'/(tag+'_x.npy'),mmap_mode='r')[:,:816])
def get_train():
    rows=[sup(t) for t in TRAIN]
    for t,(y,f,g) in zip(TRAIN,rows):
        assert len(set(zip(g,f)))==len(set(g))
    y,fold,grp=[np.concatenate(q) for q in zip(*rows)]
    assert len(y)==236600 and np.array_equal(np.unique(fold),np.arange(3))
    p=np.full((len(y),4,4),np.nan,'f4')
    for j in range(3):
        with np.load(B/'stage/oof'/('physics_%d.npz'%j)) as z:
            ix=z['index'];assert np.array_equal(ix,np.where(fold==j)[0]);p[ix]=z['pred']
    assert np.isfinite(p).all()
    return y,fold,p
def loss_np(y,p):
    m=np.ones((len(y),4),dtype='f4');m[:,2]=y[:,4];m/=m.sum(1,keepdims=True)
    return (np.abs(y[:,:4]-p)*m/SCALE).sum(1)
