"""Cross-fit the spectral proposals. Outer k is inaccessible to both levels.
For an outer training pair i,j use inner readers i->j and j->i. Existing v4
fold k readers give the held-out coarse values. No labels from a test panel.
"""
from defs41 import *
import sys,math,torch
from reader import EvidenceReader,scale_y,per_target
from edge_net import Edge
from edge_features import evidence
from concurrent.futures import ProcessPoolExecutor
D=A/'nested'
D.mkdir(exist_ok=True)
def fit_reader(j):
    y,fold,_=get_train()
    # x omits all v3 posteriors and hidden states. Only four physical views.
    x=torch.from_numpy(np.concatenate([features(t) for t in TRAIN])).cuda()
    assert x.shape==(len(y),816)
    y=torch.from_numpy(y).cuda()
    ids=torch.as_tensor(np.flatnonzero(fold==j),device='cuda')
    seed=50614+j
    torch.manual_seed(seed)
    m=EvidenceReader('physics').cuda()
    m.mu[:816]=x[ids].mean(0);m.std[:816]=x[ids].std(0).clamp_min(1.e-7)
    m.scale=scale_y(y[ids])
    def pred(x):return m(x,actions=[0,1])
    # Train every expert to match the shared representation of the parent.
    optimize(m,lambda i:per_target(y[i],m(x[i]),m.scale).sum(2).mean(),ids,32,1024,.0025)
    m.eval()
    with torch.no_grad():
        test=torch.as_tensor(np.flatnonzero(fold!=j),device='cuda')
        p=torch.cat([pred(x[i]) for i in test.split(2048)]).cpu().numpy()
    assert np.isfinite(p).all()
    save(D/('inner_%d.npz'%j),index=test.cpu().numpy(),pred=p)
    print('OK',j,p.shape)
def optimize(m,objective,ids,n_epochs,bs,lr):
    opt=torch.optim.AdamW(m.parameters(),lr=lr,betas=(.9,.97),weight_decay=.01,fused=True)
    t=time.time()
    print('training',len(ids),torch.cuda.get_device_name())
    for e in range(n_epochs):
        eta=lr*min(1.,(e+1)/2)*(.08+.92*(1+math.cos(e*math.pi/n_epochs))/2)
        opt.param_groups[0]['lr']=eta
        m.train();losses=[]
        for i in ids[torch.randperm(len(ids),device='cuda')].split(bs):
            loss=objective(i)
            opt.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(),2.)
            opt.step();losses.append(loss.detach())
        avg=float(torch.stack(losses).mean())
        assert math.isfinite(avg)
        print(e+1,round(avg,6),round(time.time()-t,2))
def pair(s):
    i=slice(s,s+128)
    return [evidence(IQ[i],P[i,a],P[i,0],a==1) for a in [0,1]]
def make_inner(j,workers):
    global IQ,P
    _,f,_=get_train()
    z=np.load(D/('inner_%d.npz'%j));idx=z['index'];P=z['pred']
    assert np.array_equal(idx,np.flatnonzero(f!=j))
    IQ=np.concatenate([np.load(V/'stage/iq'/(tag+'.npy'),mmap_mode='r')[:,0] for tag in TRAIN])[idx]
    t=time.time()
    print('features',j,len(IQ))
    dest={}
    with ProcessPoolExecutor(workers) as pool:
        for s,out in zip(range(0,len(IQ),128),pool.map(pair,range(0,len(IQ),128))):
            for a in range(2):
                for b,r in enumerate(out[a]):
                    assert np.isfinite(r).all()
                    if (a,b) not in dest:
                        path=D/('view_%d_%d_%d.tmp'%(j,a,b))
                        dest[a,b]=np.lib.format.open_memmap(path,mode='w+',dtype='f4',shape=(len(IQ),*r.shape[1:]))
                    dest[a,b][s:s+len(r)]=r
            if s%16384==0:print(s,time.time()-t)
    for (a,b),x in dest.items():
        x.flush();p=D/('view_%d_%d_%d.tmp'%(j,a,b));p.replace(p.with_suffix('.npy'))
    dump(D/('view_%d.json'%j),dict(inner_train=j,n=len(IQ),seconds=time.time()-t))
    print('OK',j)
def fit_edge(k,a):
    # Train on i and j, both the inner encoder and the edge net exclude k.
    y,f,p=get_train()
    x=[];aux=[];target=[]
    for j in range(3):
        if j==k:continue
        ids=np.load(D/('inner_%d.npz'%j))['index'];mask=(f[ids]!=k);sel=ids[mask]
        assert np.all(f[sel]!=j) and np.all(f[sel]!=k)
        for b,acc in enumerate([x,aux]):
            acc.append(np.load(D/('view_%d_%d_%d.npy'%(j,a,b)),mmap_mode='r')[mask])
        target.append(sel)
    use=np.concatenate(target)
    assert np.array_equal(np.sort(use),np.flatnonzero(f!=k))
    x,aux,yt=[torch.as_tensor(np.concatenate(arr),device='cuda') for arr in [x,aux,[y[use]]]]
    ids=torch.arange(len(yt),device='cuda')
    scale=scale_y(yt)
    torch.manual_seed(77124+2*k+a)
    m=Edge(['base','cycle'][a]).cuda();m.fit_norm(x,aux)
    def objective(i):return per_target(yt[i],m(x[i],aux[i])[:,None],scale).sum(2).mean()
    optimize(m,objective,ids,24,1024,.002)
    m.eval()
    torch.save(m.state_dict(),D/('edge_%d_%d.pt'%(k,a)))
    xx,aa=[np.concatenate([np.load(V/'refined/stage'/t/('physics_%d_%s.npy'%(a,s)),mmap_mode='r') for t in TRAIN])[f==k] for s in ['profile','aux']]
    assert np.allclose(aa[:,:4],p[f==k,a]) and np.allclose(aa[:,4:8],p[f==k,0])
    with torch.no_grad():
        u=torch.cat([m(torch.as_tensor(v,device='cuda'),torch.as_tensor(w,device='cuda')) for v,w in zip(np.array_split(xx,80),np.array_split(aa,80))]).cpu().numpy()
    assert np.isfinite(u).all()
    save(D/('oof_edge_%d_%d.npz'%(k,a)),pred=u,index=np.flatnonzero(f==k))
    print('OK',k,a,u.shape)
if __name__=='__main__':
    {'reader':fit_reader,'make':make_inner,'edge':fit_edge}[sys.argv[1]](*map(int,sys.argv[2:]))
