"""Make physical-only observation tapes. Supervision is stored separately.
First state never contains the outputs of another action. The same encode()
is called by the live implementation with lazy evidence acquisition.
"""
from defs41 import *
import sys,torch
from edge_net import models,average
from net41 import WIDTH
from data import COL
D=A/'nested';DEST=A/'t3'
def encode(a,base,raw,feat,edge=None,aux=None):
    v=raw.copy()
    if edge is not None:
        assert a in (0,1)
        # No field verifier from v4 knows these examples. Use the physical
        # estimator, with a raw/edge 1:3 SNR blend, as a proposed measurement.
        v=edge.copy()
        v[:,1]=.25*raw[:,1]+.75*edge[:,1]
    old=v if a==0 else base
    pieces=[v,raw,old,(v-old)/SCALE,np.abs(v-old)/SCALE,feat]
    if aux is not None:pieces.append(aux)
    full=np.concatenate(pieces,axis=1).astype('f4')
    assert full.shape[1]<=WIDTH and np.isfinite(full).all()
    return np.pad(full,((0,0),(0,WIDTH-full.shape[1])))
def make_inputs(x,p,ed,aux):
    out=[]
    for a in range(p.shape[1]):
        f=x[:,COL[ACTIONS[a] if a else 'base']]
        out.append(encode(a,None if not a else out[0][:,:4],p[:,a],f,ed.get(a),aux.get(a)))
    return np.stack(out,1)
def edge_oof(f,a):
    p=np.full((len(f),4),np.nan,'f4')
    for k in range(3):
        with np.load(D/('oof_edge_%d_%d.npz'%(k,a))) as u:
            ids=u['index'];assert np.array_equal(ids,np.flatnonzero(f==k))
            p[ids]=u['pred']
    assert np.isfinite(p).all()
    return p
def arrays(tags):
    x=np.concatenate([features(t) for t in tags])
    if tags==TRAIN:
        y,f,p=get_train()
        ed={a:edge_oof(f,a) for a in [0,1]}
    elif tags==DEV:
        y=np.concatenate([sup(t)[0] for t in tags])
        p=np.concatenate([np.load(B/'artifacts/predictions'/('physics_'+t+'.npz'))['potential'] for t in tags])
        ed={}
    else:raise ValueError('unapproved split')
    aux={}
    for a in [0,1]:
        def stack(k):
            return np.concatenate([np.load(V/'refined/stage'/t/('physics_%d_%s.npy'%(a,k)),mmap_mode='r') for t in tags])
        aux[a]=stack('aux')
        assert np.allclose(aux[a][:,:4],p[:,a]) and np.allclose(aux[a][:,4:8],p[:,0])
        if a not in ed:
            nets=models('physics',['base','cycle'][a],'cuda')
            prof=stack('profile')
            ed[a]=np.concatenate([average(nets,torch.from_numpy(q).cuda(),torch.from_numpy(v).cuda()).cpu().numpy() for q,v in zip(np.array_split(prof,24),np.array_split(aux[a],24))])
    z=make_inputs(x,p,ed,aux)
    iq=np.concatenate([np.load(V/'stage/iq'/(t+'.npy'),mmap_mode='r')[:,0] for t in tags])
    assert np.isfinite(iq).all() and np.isfinite(z).all()
    assert np.abs((iq**2).sum(1).mean(1)-1).max()<.0001
    loss=np.stack([loss_np(y,z[:,a,:4]) for a in range(4)],1)
    gain=loss[:,:1]-loss[:,1:]
    return z,iq,y,gain,loss
def write(tags,name):
    z,iq,y,gain,loss=arrays(tags)
    DEST.mkdir(exist_ok=True)
    report=dict(n=len(y),tags=tags,counts=[len(sup(t)[0]) for t in tags],shape=list(z.shape),risks=loss.mean(0).tolist(),gain=gain.mean(0).tolist(),mean_abs=np.abs(y[:,None,:4]-z[:,:,:4]).mean(0).tolist(),files={})
    for k,val in [('z',z),('iq',iq)]:
        p=DEST/(name+'_'+k+'.npy')
        with p.with_suffix('.tmp').open('wb') as h:np.save(h,val)
        p.with_suffix('.tmp').replace(p);report['files'][p.name]=sha(p)
    p=DEST/(name+'_targets.npz');save(p,y=y,gain=gain)
    report['files'][p.name]=sha(p)
    if name=='train':
        mu=z.mean(0,dtype='f8').astype('f4')
        std=z.std(0,dtype='f8').clip(1.e-7).astype('f4')
        save(R/'config/stats3.npz',mu=mu,std=std)
    dump(DEST/(name+'.json'),report)
    print('OK',name,len(y),loss.mean(0),report['files'])
def traincheck():
    v=json.loads((B/'tests/data_splits.json').read_text())
    assert v['within_task_cross_partition_overlaps']==0 and not v['t3_vs_t4_nonzero']
    hist={}
    for t in TRAIN+DEV:
        y,f,g=sup(t)
        assert len(np.unique(g))==len(set(zip(g,f)))
        hist[t]=dict(n=len(y),groups=len(np.unique(g)),fold=np.bincount(f).tolist())
    for u in TAGS:assert not set(sup(u+'_train')[2]).intersection(sup(u+'_dev')[2])
    dump(R/'tests/data_groups.json',dict(parent=sha(B/'tests/data_splits.json'),overlap=v['within_task_cross_partition_overlaps'],inventory=hist))
if __name__=='__main__':
    traincheck()
    if sys.argv[1]=='dev':write(DEV,'dev')
    elif sys.argv[1]=='train':write(TRAIN,'train')
    else:raise ValueError('unknown role')
