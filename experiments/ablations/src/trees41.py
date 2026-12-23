"""Strong CPU baselines. No neural or LLM features are used by these forests."""
from pathlib import Path
import json, numpy as np, os, sys, time
from frequency import PortableForest
from defs41 import A,R,W,dump,sha
def design(z0,z1):
    return z0,np.concatenate([z0,z1],1)
def fit(name,x,y):
    from sklearn.ensemble import ExtraTreesRegressor
    w=W/'trees';w.mkdir(exist_ok=True)
    # Numeric array export using v4 forest storage layout. Never save a pickle.
    net=ExtraTreesRegressor(n_estimators=112,max_features=.43,min_samples_leaf=10 if len(x)<50000 else 36,max_depth=15 if len(x)<50000 else 12,n_jobs=14,random_state=4134)
    x=np.ascontiguousarray(x,dtype='f4')
    print('train',name,x.shape,y.shape)
    net.fit(x,y)
    trees=net.estimators_
    roots=np.cumsum([0]+[e.tree_.node_count for e in trees])[:-1]
    left=[];right=[];idx=[];cut=[];values=[]
    for r,t in zip(roots,trees):
        c=t.tree_
        left.append(np.where(c.children_left<0,-1,r+c.children_left));right.append(np.where(c.children_right<0,-1,r+c.children_right))
        idx.append(c.feature);cut.append(c.threshold);values.append(c.value[:,:,0])
    path=w/(name+'.npz')
    np.savez_compressed(path,left=np.concatenate(left).astype('i4'),right=np.concatenate(right).astype('i4'),
             feature=np.concatenate(idx).astype('i2'),cut=np.concatenate(cut),value=np.concatenate(values).astype('f4'),roots=roots)
    f=PortableForest(path)
    check=f.predict(x[:512]);ref=net.predict(x[:512])
    assert np.allclose(check,ref,rtol=5.e-5,atol=1.e-5)
    print('fit',name,len(f.value),sha(path))
    return f
def train4():
    d=np.load(A/'t4/train_x.npz');t=np.load(A/'t4/train_y.npz')
    z=d['z0'];x,y=design(z,d['z1'])
    q=t['quality'];u=.2*q[:,:,0]+.8*q[:,:,1]
    bw=t['bw']-z[:,1]
    gain=u.max(1)-u[:,:7].max(1)
    a=fit('initial4',x,np.column_stack([u[:,:7],gain,bw*15]))
    b=fit('extra4',y,np.column_stack([u,bw*15]))
    val=np.load(A/'t4/dev_x.npz')['z0']
    th=float(np.median(a.predict(val)[:,7]))
    dump(W/'trees/dev4.json',dict(threshold=th,n=len(z),dev=len(val)))
def train3():
    x=np.load(A/'t3/train_z.npy',mmap_mode='r')[:,0,:259]
    gx=np.load(A/'t3/train_targets.npz')['gain']
    f=fit('gain3',x,gx.clip(-1.5,1.5))
    dev=f.predict(np.load(A/'t3/dev_z.npy',mmap_mode='r')[:,0,:259])
    th=[max(0.,float(np.median(dev[:,:k].max(1)))) for k in (2,3)]
    dump(W/'trees/dev3.json',dict(threshold=th[0],stream_th=th[1],n=len(x),dev=len(dev)))
def predict4(z0,z1):
    a=PortableForest(W/'trees/initial4.npz');b=PortableForest(W/'trees/extra4.npz')
    x,y=design(z0,z1);x=a.predict(x);y=b.predict(y)
    return np.column_stack([x[:,:7],(z0[:,1]+x[:,-1]/15).clip(.03,.48),x[:,7],y[:,:-1],(z0[:,1]+y[:,-1]/15).clip(.03,.48)])
def predict3(z):
    f=PortableForest(W/'trees/gain3.npz')
    return f.predict(z[:,0,:259])
if __name__=='__main__':
    {'t3':train3,'t4':train4}[sys.argv[1]]()
    print('DONE')
