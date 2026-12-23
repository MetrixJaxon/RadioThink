"""CPU Extra Trees comparator for RadioThink v4.1, one optional observation.
This post-evaluation wrapper only uses frozen numeric forests and v4 physical readers.
"""
from pathlib import Path
import sys,os,argparse,hashlib,json
ROOT=Path(__file__).resolve().parent
v=ROOT/'upstream/v4'
if v.is_dir():os.environ['RT4']=str(v)
else:
    v=Path(os.environ.get('RT4',ROOT.parent/'radiothink_v4_20261217T0458Z'))
    if not v.is_dir():v=ROOT.parent/'RadioThink_v4'
    os.environ['RT4']=str(v)
sys.path[:0]=[str(ROOT/'src'),str(v/'src'),str(v/'legacy')]
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ.setdefault(k,'1')
import numpy as np
from frequency import PortableForest,recover
from t4phy41 import initial,revisit,ALL,K
from serve import normalize
from defs41 import ACTIONS,NAMES,sha
class Tree:
    def __init__(self,task):
        if task not in ('estimate','stream','recover'):raise ValueError(task)
        self.task=task
        self.stream=task=='stream'
        t=4 if task=='recover' else 3
        lock=json.loads((ROOT/('config/sealed%d.json'%t)).read_text())
        for key,h in lock['files'].items():
            if key.startswith('weights/trees/') or key.startswith('src/') and (ROOT/key).exists():
                if sha(ROOT/key)!=h:raise RuntimeError('Hash mismatch: '+key)
        for key,h in lock['parents'].items():
            if (v/key).is_file() and key.startswith(('src/','guarded/weights/','refined/weights/')) and sha(v/key)!=h:
                raise RuntimeError('Hash mismatch: '+key)
        w=ROOT/'weights/trees'
        self.th=json.loads((w/('dev%d.json'%t)).read_text())['stream_th' if self.stream else 'threshold']
        if t==4:
            self.first=PortableForest(w/'initial4.npz');self.second=PortableForest(w/'extra4.npz')
        else:
            from live41 import Measure
            self.meas=Measure('cpu')
            self.first=PortableForest(w/'gain3.npz')
    def estimate(self,rows,budget):
        x=normalize(rows[:,0] if self.stream else rows)
        z,st=self.meas.first(x)
        vals=self.first.predict(z[:,:259])[:,:3 if self.stream else 2]
        call=vals.max(1)>self.th if budget=='dev' else np.full(len(x),budget=='always')
        act=np.where(call,vals.argmax(1)+1,0)
        pred=z[:,:4].copy()
        for a in range(1,1+vals.shape[1]):
            idx=np.flatnonzero(act==a)
            if not len(idx):continue
            obs=self.meas.later(a,idx,st,(lambda ix:rows[ix,1:]) if self.stream else None)
            pred[idx]=obs[:,:4]
        return dict(action=act,action_name=np.array(ACTIONS)[act],values=vals,threshold=np.full(len(x),self.th),
                    before=z[:,:4],pred=pred,extra_samples=np.where(act==3,3072,0),fields=np.tile(np.array(NAMES),(len(x),1)))
    def recovery(self,rows,budget):
        x=normalize(rows)
        z,c=initial(x);a=self.first.predict(z)
        score=a[:,K]
        call=score>self.th if budget=='dev' else np.full(len(x),budget=='always')
        ids=np.flatnonzero(call)
        ii=a[:,:K].argmax(1);sel=ii.copy()
        fi=c[np.arange(len(c)),ii];f=fi.copy()
        bi=(z[:,1]+a[:,-1]/15).clip(.03,.48);b=bi.copy()
        if len(ids):
            _,v,allc=revisit(x[ids],z[ids],c[ids])
            out=self.second.predict(np.concatenate([z[ids],v],axis=1))
            sel[ids]=out[:,:-1].argmax(1)
            f[ids]=allc[np.arange(len(ids)),sel[ids]]
            b[ids]=(z[ids,1]+out[:,-1]/15).clip(.03,.48)
        return dict(recovered=recover(x,f,b),fc=f,bw=b,value=score,action=call,threshold=np.full(len(x),self.th),
                 candidate=np.array(ALL)[sel],method=sel,initial_id=ii,initial_fc=fi,initial_bw=bi,
                 filter_center=z[:,0],filter_width=z[:,1])
    def predict(self,x,budget='dev',batch=32):
        if budget not in ('never','always','dev') or batch<1:raise ValueError('invalid budget or batch')
        need=(4,2,1024) if self.stream else (2,1024)
        if x.shape[1:]!=need or not len(x) or x.dtype.kind!='f':raise ValueError('Expected float I/Q rows of shape '+str(need))
        fn=self.recovery if self.task=='recover' else self.estimate
        parts=[fn(x[i:i+batch],budget) for i in range(0,len(x),batch)]
        out={k:np.concatenate([p[k] for p in parts]) for k in parts[0]}
        if not all(np.isfinite(v).all() for v in out.values() if v.dtype.kind=='f'):raise ValueError('nonfinite output')
        return out
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task',choices=['estimate','stream','recover'])
    parser.add_argument('iq',type=Path);parser.add_argument('out',type=Path)
    parser.add_argument('--budget',choices=['dev','never','always'],default='dev')
    parser.add_argument('--batch',type=int,default=32)
    a=parser.parse_args()
    if a.out.exists() or a.out.suffix.lower()!='.npz' or not a.out.parent.is_dir():parser.error('Use a new .npz path')
    x=np.load(a.iq,mmap_mode='r',allow_pickle=False)
    model=Tree(a.task);d=model.predict(x,a.budget,a.batch)
    with a.out.open('xb') as f:np.savez_compressed(f,**d,budget=a.budget,model='trees',task=a.task)
    print(json.dumps(dict(task=a.task,n=len(x),calls=int(np.count_nonzero(d['action'])),out=str(a.out))))
