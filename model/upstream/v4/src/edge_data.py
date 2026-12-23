"""Build training and dev features only. Held-out data are processed after model freeze."""
from pathlib import Path
import numpy as np,os,time,json,sys
from concurrent.futures import ProcessPoolExecutor
from edge_features import evidence
R=Path(__file__).resolve().parents[1]
B=R/'guarded'
F=R/'refined'
TRAIN=['source_train','sim_train','stress_train']
DEV=['source_dev','sim_dev','stress_dev']
def oof(mode):
    part=np.concatenate([np.load(B/'stage/packed'/(t+'_supervision.npz'))['part'] for t in TRAIN])
    a=np.zeros((len(part),2,4),dtype='f4');seen=np.zeros(len(part),int)
    for j in range(3):
        with np.load(B/'stage/oof'/(mode+'_'+str(j)+'.npz')) as z:
            ids=z['index']
            assert np.array_equal(ids,np.where(part%3==j)[0])
            a[ids]=z['pred'][:,:2];seen[ids]+=1
    assert np.all(seen==1)
    return a
def part(i):
    sl=slice(i,i+128)
    x=IQ[sl]
    out=[]
    for mode in ('fusion','physics'):
        p=P[mode][sl]
        for a in (0,1):
            v,w=evidence(x,p[:,a],p[:,0],a==1)
            out.extend([v,w])
    return i,out
def build(t,workers):
    if t not in TRAIN+DEV:raise ValueError(t)
    global IQ,P
    base=F/'stage'/t
    base.mkdir(exist_ok=True)
    if (base/'ready.json').exists():return
    start=time.time()
    arr=np.load(R/'stage/iq'/(t+'.npy'),mmap_mode='r')
    IQ=np.ascontiguousarray(arr[:,0]);n=len(IQ)
    P={}
    for mode in ['fusion','physics']:
        if t in TRAIN:
            off=sum(len(np.load(B/'stage/packed'/(u+'_supervision.npz'))['part']) for u in TRAIN[:TRAIN.index(t)])
            P[mode]=oof(mode)[off:off+n]
        else:
            P[mode]=np.load(B/'artifacts/predictions'/(mode+'_'+t+'.npz'))['potential'][:,:2]
        assert len(P[mode])==n
    print('LOADED',t,n,round(time.time()-start,2))
    dst={}
    with ProcessPoolExecutor(workers) as pool:
        for i,values in pool.map(part,range(0,n,128)):
            for a,v in enumerate(values):
                key='%s_%d_%s'%(['fusion','physics'][a//4],(a//2)%2,'profile' if a%2==0 else 'aux')
                if key not in dst:
                    dst[key]=np.lib.format.open_memmap(base/(key+'.tmp'),mode='w+',dtype='f4',shape=(n,*v.shape[1:]))
                dst[key][i:i+len(v)]=v
            if i%16384==0:print('chunk',t,i,'elapsed',round(time.time()-start,1))
    for k,x in dst.items():
        x.flush();(base/(k+'.tmp')).replace(base/(k+'.npy'))
    (base/'ready.json').write_text(json.dumps(dict(rows=n,seconds=time.time()-start)))
    print('DONE',t,n,round(time.time()-start,2))
if __name__=='__main__':
    build(sys.argv[1],int(os.environ.get('CPU4','20')))
