"""Train and verify the actual all-layer LoRA on training records only."""
from defs41 import *
from net41 import *
import time,sys,gc
def main():
    t=time.time();dev=torch.device('cuda:0')
    init_seed(3107)
    t0=TRAIN[1]
    n=128
    x=features(t0)[:n]
    y=sup(t0)[0][:n]
    iq=np.load(V/'stage/iq'/(t0+'.npy'),mmap_mode='r')[:n,0].copy()
    z=np.zeros((n,4,WIDTH),'f4')
    for a,(start,end) in enumerate(zip([0,225,316,543],[225,316,543,816])):
        z[:,a,8:8+end-start]=x[:,start:end]
        z[:,a,:4]=x[:,:4]
    mu=z.mean(0);std=z.std(0).clip(1.e-7)
    # These inputs and synthetic zero-gain targets test memory and backprop only.
    z,y,iq=[torch.from_numpy(f).to(dev) for f in (z,y,iq)]
    kind=sys.argv[1];fast='slow' not in sys.argv
    net=Q3(dev,kind,mu,std,36,fast).to(dev)
    print('loaded',stat(net),torch.cuda.get_device_name(),time.time()-t,flush=True)
    net.eval()
    with torch.no_grad():
        n=4
        a=torch.arange(n,device=dev)%3+1
        b,l,_=net(iq[:n],z[:n,0])
        p,k,new=net(iq[:n],z[:n,0],z[torch.arange(n),a],a)
        c,q,_=net(iq[:n],z[:n,0],z[torch.arange(n),a]+10,a)
        print('causal test',float((p-b).abs().max()),float((l-k).abs().max()),float((q-k).abs().max()))
        assert torch.equal(c,p) and torch.equal(q,k)
        assert torch.isfinite(new).all() and float((l-k).abs().max())<.004
    net.train()
    opt=torch.optim.AdamW(optim_sets(net,2.e-5,.00045),fused=True)
    watch={k:v for k,v in net.named_parameters() if is_lora(k) and '.self_attn.q_proj.b.' in k}
    before={k:v.detach().clone() for k,v in watch.items()}
    records=[]
    for n in [int(s) for s in sys.argv[2:] if s.isdigit()]:
        start=time.time();torch.cuda.reset_peak_memory_stats()
        for i in range(3):
            a=torch.arange(n,device=dev)%3+1
            opt.zero_grad(set_to_none=True)
            p=net(iq[:n],z[:n,0],z[torch.arange(n),a],a)
            loss,tr=objective3(p,y[:n],torch.zeros(n,3,device=dev),net.scale)
            (loss*16).backward()
            params=[v for v in net.parameters() if v.requires_grad]
            torch._foreach_mul_([v.grad for v in params],1/16.)
            g=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            opt.step()
            torch.cuda.synchronize()
            if i==0:start=time.time()
        sec=(time.time()-start)/2.
        delta=[float((v-before[k]).norm()) for k,v in watch.items()]
        if kind=='lora':assert len(delta)==36 and min(delta)>0
        assert all(v.grad is None for v in net.parameters() if not v.requires_grad)
        rec=dict(n=n,seconds=sec,sps=n/sec,peak_GiB=torch.cuda.max_memory_allocated()/2**30,loss=float(loss),gradient=float(g),updated_blocks=len(delta),min_delta=min(delta) if delta else 0.)
        print('PASS',rec)
        records.append(rec)
        dump(R/'tests'/('pilot_'+socket.gethostname().split('.')[0]+'_'+kind+'_'+str(int(fast))+'.json'),dict(counts=stat(net),trials=records))
if __name__=='__main__':main()
