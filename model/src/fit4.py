"""Separated from T3 to avoid exposing unrelated task adapters to interference."""
from sync41 import *
from q4 import *
from t4phy41 import recover,rho
import argparse
def data4(tag,dev):
    assert tag in ('train','dev')
    root=A/'t4'
    d={}
    manifest=json.loads((root/(tag+'.json')).read_text())
    for q in ['x','y']:
        f=root/(tag+'_'+q+'.npz')
        assert sha(f)==manifest['files'][q]
        with np.load(f) as z:
            for k in z:
                d[k]=torch.as_tensor(z[k],device=dev) if k in ('z0','z1','iq','iq2','quality','bw') else z[k]
    return d
def trainbatch(d,i):return d['iq'][i],d['z0'][i],d['iq2'][i],d['z1'][i]
def dev_score4(matrix,d):
    raw=raw4(matrix)
    assert np.isfinite(matrix).all()
    price=float(np.median(raw[2]))
    x=d['iq'].cpu().numpy();ref=d['ref'];y=d['bw'].cpu().numpy()
    vals={}
    for label,pr in [('direct',1.e4),('adaptive',price),('always',-1.e4)]:
        p=decisions4(raw,d['cand'],pr)
        z=recover(x,p['fc'],p['bw'])
        vals[label]=dict(rho64=float(rho(ref,z,64).mean()),rho1024=float(rho(ref,z,1024).mean()),
                  fc_mae=float(abs(p['fc']-d['fc']).mean()),bw_mae=float(abs(p['bw']-y).mean()),
                  actions=int(p['action'].sum()),candidates=np.bincount(p['method'],minlength=J).tolist())
    return dict(score=vals['adaptive']['rho1024'],threshold=price,**vals)
@torch.no_grad()
def validate4(net,d,rank,world,batch):
    net.eval();rows=[];n=len(d['z0'])
    pre=(d['iq'].ndim==3 and tuple(d['iq'].shape[1:])==(81,2560))
    assert n%world==0
    sel=torch.arange(rank,n,world,device=d['z0'].device)
    for i in sel.split(batch):
        v=flat4(net(*trainbatch(d,i),allow_preencoded=pre))
        rows.append(v)
    pred=together(torch.cat(rows)).reshape(world,-1,K+J+3).transpose(0,1).reshape(n,-1).cpu().numpy()
    return dev_score4(pred,d)
@torch.no_grad()
def causal4(m,d,rank,world):
    m.eval()
    pre=(d['iq'].ndim==3 and tuple(d['iq'].shape[1:])==(81,2560))
    i=torch.arange(3,device=d['z0'].device)
    x,u,v,s=trainbatch(d,i)
    a=m(x,u,v,s,allow_preencoded=pre)
    b=m(x,u,-v.roll(100,-1),s+1.,allow_preencoded=pre)
    c=m(x,u,allow_preencoded=pre)
    diff=max(float((a[j]-b[j]).abs().max()) for j in range(3))
    drift=max(float((a[j]-c[j]).abs().max()) for j in range(3))
    assert diff==0. and drift<.01,(diff,drift)
    return dict(replaced_tool_max_diff=diff,omitted_tool_fp_drift=drift)
def main(args):
    rank,world,dev=start();init_seed(args.seed)
    w=lock_dirs(args.run,args.resume,rank)
    d=data4('train',dev);dv=data4('dev',dev)
    with np.load(R/'config/stats4.npz') as f:m=Q4(dev,args.kind,f['mu'],f['std']).to(dev)
    opt=torch.optim.AdamW(optim_sets(m,args.lr,args.hlr),betas=(.9,.98),fused=True)
    params=[v for v in m.parameters() if v.requires_grad]
    synchronize(params)
    n=len(d['z0']);steps=math.ceil(n/args.batch)
    acc=args.batch//args.micro//world;assert args.micro*world*acc==args.batch
    runs=args.epochs*steps
    best=-1.;hist=[];factor=16.;skipped=0;start_ep=0
    if args.resume:
        obj=torch.load(w/'last.pt',map_location='cpu',weights_only=True)
        load_partial(m,obj['model']);opt.load_state_dict(obj['optimizer'])
        start_ep=obj['epoch'];hist=obj['history'];factor=obj['factor'];best=obj['best'];skipped=obj['skipped'];del obj
    meta=dict(params=stat(m),n=n,steps=steps,world=world,host=socket.gethostname(),args=vars(args),
              norm_hash=sha(R/'config/stats4.npz'),plan=sha(R/'config/plan.json'),train_manifest=sha(A/'t4/train.json'))
    causal=causal4(m,d,rank,world)
    announce(rank,'READY',meta,causal)
    if rank==0:dump(w/'meta.json',meta)
    watch=update_audit(m);first=True
    t0=time.time();last=t0;buf=[]
    for e in range(start_ep,args.epochs):
        m.train();init_seed(args.seed+rank+1000*(1+e))
        ids=epoch_order(n,args.batch,args.seed,e)
        ids=torch.as_tensor(ids.reshape(steps,world,-1)[:,rank].copy(),device=dev)
        for j,ij in enumerate(ids):
            it=e*steps+j
            lr_set(opt,it,runs,min(70,runs//8))
            opt.zero_grad(set_to_none=True)
            sub=[]
            for i in ij.split(args.micro):
                pre=(d['iq'].ndim==3 and tuple(d['iq'].shape[1:])==(81,2560))
                res=m(*trainbatch(d,i),allow_preencoded=pre)
                loss,trend=loss4(res,d['quality'][i],d['bw'][i])
                (loss*(factor/acc)).backward();sub.append(trend)
            grad=reduce_grads(opt,params,factor)
            if grad is None:
                skipped+=1;factor=max(.125,factor/2)
                announce(rank,'skipped',it,skipped,'scale',factor)
                assert skipped<=max(5,it//50) and torch.isfinite(loss)
                continue
            if first:
                sync=check_sync(params)
                if rank==0:
                    delta=audit(m,watch)
                    dump(w/'sync.json',dict(max_difference=sync,updated=delta,n_blocks=len(delta),world=world,causal=causal,frozen_no_grad=True))
                    print('SYNCHRONIZED',world,'changed LoRA blocks',len(delta),sync)
                first=False
            buf.append(torch.stack(sub).mean(0))
            if j in (0,2,steps-1) or (j+1)%20==0:
                tr=avg(torch.stack(buf).mean(0)).tolist()
                now=time.time()
                if rank==0:
                    row=dict(step=it+1,epoch=e+1,train=tr,gnorm=float(grad),scale=factor,seconds=now-t0,
                             sps=len(buf)*args.batch/(now-last),peak_GiB=torch.cuda.max_memory_allocated()/2**30)
                    print('STEP',it+1,'/',runs,'loss',np.round(tr,6),'gnorm',round(float(grad),4),'sps',round(row['sps'],2),'GiB',round(row['peak_GiB'],2))
                    record(w/'steps.jsonl',row)
                buf=[];last=time.time()
        sync=check_sync(params)
        val=validate4(m,dv,rank,world,args.micro*2)
        hist.append(dict(epoch=e+1,step=it+1,sec=time.time()-t0,valid=val,sync=sync))
        announce(rank,'VALID',e+1,{k:round(v['rho1024'],6) for k,v in val.items() if isinstance(v,dict)},val['adaptive'])
        if rank==0:
            obj=dict(model=train_state(m),meta=meta,score=val,epoch=e+1,step=it+1)
            if val['score']>best:
                best=val['score'];atomic_pt(obj,w/'best.pt')
            dump(w/'history.json',hist)
            atomic_pt(dict(**obj,optimizer=opt.state_dict(),factor=factor,history=hist,best=best,skipped=skipped),w/'last.pt')
            del obj
        barrier();last=time.time()
    if rank==0:
        assert not first
        dump(w/'done.json',dict(best=best,steps=it+1,skipped=skipped,sha256=sha(w/'best.pt'),seconds=time.time()-t0))
        print('DONE',best)
    barrier();end(world)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('run');ap.add_argument('kind',choices=['lora','frozen','small','smallrf'])
    ap.add_argument('--seed',type=int,default=4231);ap.add_argument('--micro',type=int,required=True)
    ap.add_argument('--batch',type=int,default=128);ap.add_argument('--epochs',type=int,default=9)
    ap.add_argument('--lr',type=float,default=2.0e-5);ap.add_argument('--hlr',type=float,default=.00055)
    ap.add_argument('--resume',action='store_true')
    main(ap.parse_args())
