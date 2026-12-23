"""T3 supervised fine-tuning. No test panel is loaded by this program."""
from sync41 import *
import argparse
def unpack(name,dev,use_iq):
    root=Path(os.environ['RUNTIME'])/'t3'
    def get(k):return torch.from_numpy(np.load(root/(name+'_'+k+'.npy'),mmap_mode='c')).to(dev)
    z=get('z')
    iq=get('iq') if use_iq else z[:,0,0:1]
    with np.load(root/(name+'_targets.npz')) as u:y,g=[torch.as_tensor(u[k],device=dev) for k in ['y','gain']]
    return iq,z,y,g
@torch.no_grad()
def validate(net,batch,inputs,rank,world,short=False):
    net.eval()
    iq,z,y,g=inputs
    pre=(iq.ndim==3 and iq.shape[1:]==(81,2560))
    assert len(z)%world==0
    ids=torch.arange(rank,len(z),world,device=z.device)
    if short:ids=ids[:min(256//world,len(ids))]
    rows=[]
    for ix in ids.split(batch):
        a=ix.new_ones(len(ix))
        out,v,new=net(iq[ix],z[ix,0],z[ix,1],a,allow_preencoded=pre)
        cal=(v[:,1]>torch.maximum(v[:,0],v[:,0].new_zeros(len(ix))))
        if cal.any():
            sel=ix[cal];new[cal]=net(iq[sel],z[sel,0],z[sel,2],a[cal]+1,allow_preencoded=pre)[2]
        rows.append(torch.cat([out,new,v],1))
    allpred=together(torch.cat(rows)).reshape(world,len(ids),11).transpose(0,1).reshape(-1,11).cpu().numpy()
    assert np.isfinite(allpred).all()
    lab=y[:len(allpred)].cpu().numpy()
    s=allpred[:,8:]
    value=s[:,:2].max(1)
    th=max(0.,float(np.median(value)))
    act=np.where(value>th,s[:,:2].argmax(1)+1,0)
    pred=np.where((act>0)[:,None],allpred[:,4:8],allpred[:,:4])
    per=loss_np(lab,pred)
    avg=[float(k.mean()) for k in (np.split(per,[8192,16384]) if not short else [per])]
    err=abs(pred-lab[:,:4]);err[:,2]*=lab[:,4]/max(lab[:,4].mean(),1.e-9)
    return dict(score=float(np.mean(avg)),domains=avg,mae=err.mean(0).tolist(),base_risk=float(loss_np(lab,allpred[:,:4]).mean()),
                threshold=th,stream_th=max(0.,float(np.median(s.max(1)))),count=np.bincount(act,minlength=3).tolist(),
                value_mean=s.mean(0).tolist(),gain_mse=float(((s-g[:len(s)].cpu().numpy())**2).mean()))
def main(args):
    rank,world,dev=start();init_seed(args.seed)
    assert args.batch%(args.micro*world)==0
    acc=args.batch//args.micro//world
    w=lock_dirs(args.run,args.resume,rank)
    t0=time.time()
    with np.load(R/'config/stats3.npz') as u:mu,sd=u['mu'],u['std']
    net=Q3(dev,args.kind,mu,sd,args.layers).to(dev)
    params=[v for v in net.parameters() if v.requires_grad]
    synchronize(params)
    iq,z,y,g=unpack('train',dev,args.kind!='small')
    valid=unpack('dev',dev,args.kind!='small')
    opt=torch.optim.AdamW(optim_sets(net,args.lr,args.hlr),betas=(.9,.98),fused=True)
    steps=math.ceil(len(y)/args.batch); limit=args.limit or args.epochs*steps
    assert steps*args.batch>=len(y)
    history=[];best=1.e6;start_ep=0;start_step=0;factor=16.;skipped=0
    meta=dict(params=stat(net),world=world,host=socket.gethostname(),device=torch.cuda.get_device_name(),args=vars(args),n=len(y),steps=steps,max_steps=limit,
              token_layout=[len(net.rfnet.begin[0]),81,len(net.rfnet.after[0]),5,5] if net.rfnet.big else [],norm_hash=sha(R/'config/stats3.npz'),plan=sha(R/'config/plan.json'))
    if args.resume:
        d=torch.load(w/'last.pt',map_location='cpu',weights_only=True)
        assert d['meta']['args']['kind']==args.kind and d['meta']['args']['seed']==args.seed
        load_partial(net,d['model']);opt.load_state_dict(d['optimizer'])
        history=d['history'];best=d['best'];start_ep,start_step=divmod(d['step'],steps);factor=d['factor'];skipped=d['skipped'];del d
    if rank==0:
        dump(w/'meta.json',meta);print('READY',meta,round(time.time()-t0,1))
    watch=update_audit(net);started=time.time();last=started;prev_loss=[]
    def checkpoint(ep,step,score=None):
        bestmode=score is not None
        obj=dict(model=train_state(net),step=step,epoch=ep,meta=meta,score=score)
        if not bestmode:obj.update(optimizer=opt.state_dict(),best=best,history=history,factor=factor,skipped=skipped)
        atomic_pt(obj,w/('best.pt' if bestmode else 'last.pt'))
    first=True
    for e in range(start_ep,args.epochs):
        net.train();init_seed(args.seed+rank+1000*(1+e))
        ids=epoch_order(len(y),args.batch,args.seed,e)
        assert len(ids)==steps
        # Each row gets all three counterfactual gain targets. Its update suffix
        # is randomized independently of truth with a fixed action mixture.
        acts=np.random.default_rng(args.seed+e+9001).choice([1,2,3],size=ids.shape,p=[.55,.15,.30])
        ids=torch.as_tensor(ids.reshape(steps,world,-1)[:,rank].copy(),device=dev)
        acts=torch.as_tensor(acts.reshape(steps,world,-1)[:,rank].copy(),device=dev)
        if args.resume and e==start_ep and start_step:
            init_seed(args.seed+rank+1000*(1+e)+start_step)
        for j in range(start_step if e==start_ep else 0,steps):
            it=e*steps+j
            lr_set(opt,it,limit,min(110,max(3,limit//12)))
            opt.zero_grad(set_to_none=True)
            sub=[]
            for ix,a in zip(ids[j].split(args.micro),acts[j].split(args.micro)):
                pre=(iq.ndim==3 and iq.shape[1:]==(81,2560))
                p=net(iq[ix],z[ix,0],z[ix,a],a,allow_preencoded=pre)
                loss,vals=objective3(p,y[ix],g[ix],net.scale)
                (loss*(factor/acc)).backward();sub.append(vals)
            grad=reduce_grads(opt,params,factor)
            if grad is None:
                skipped+=1;factor=max(.125,factor/2)
                announce(rank,'skipped',it,skipped,'scale',factor)
                assert skipped<=max(6,it//50) and torch.isfinite(loss)
                continue
            if first:
                diff=check_sync(params)
                if rank==0:
                    updates=audit(net,watch)
                    dump(w/'sync.json',dict(world=world,updates=updates,max_param_difference=diff,n_blocks=len(updates),step=it+1,frozen_no_grad=True))
                    print('SYNCHRONIZED',world,'LoRA blocks updated',len(updates),diff)
                first=False
            prev_loss.append(torch.stack(sub).mean(0))
            if (it+1)%20==0 or (it+1) in (1,3,5,limit) or j==steps-1:
                m=avg(torch.stack(prev_loss).mean(0)).tolist()
                sec=time.time()
                if rank==0:
                    rec=dict(epoch=e+1,batch=j+1,step=it+1,train=m,gnorm=float(grad),scale=factor,lr=opt.param_groups[0]['lr'],
                             seconds=sec-started,sps=len(prev_loss)*args.batch/(sec-last),peak_GiB=torch.cuda.max_memory_allocated()/2**30)
                    print('STEP',it+1,'/',limit,'loss',np.round(m,6),'norm',round(float(grad),5),'sps',round(rec['sps'],2),'GiB',round(rec['peak_GiB'],2),'sec',round(rec['seconds']))
                    record(w/'steps.jsonl',rec)
                prev_loss=[];last=time.time()
            if (it+1)%400==0 and j+1<steps and it+1<limit:
                if rank==0:checkpoint(e+1,it+1)
                barrier()
            if it+1>=limit:break
        ck=check_sync(params)
        val=validate(net,args.micro*2,valid,rank,world,short=bool(args.limit))
        report=dict(epoch=e+1,step=it+1,elapsed=time.time()-started,valid=val,max_param_delta=ck)
        history.append(report);announce(rank,'VALID',report)
        if val['score']<best:
            best=val['score']
            if rank==0:checkpoint(e+1,it+1,val)
        if rank==0:
            dump(w/'history.json',history)
            checkpoint(e+1,it+1)
        barrier();last=time.time()
        if it+1>=limit:break
    if rank==0:
        assert not first
        dump(w/'done.json',dict(best=best,steps=it+1,skipped=skipped,sha256=sha(w/'best.pt'),seconds=time.time()-started,smoke=bool(args.limit)))
        print('DONE',args.run,best)
    barrier();end(world)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('run');ap.add_argument('kind',choices=['lora','frozen','small','smallrf'])
    ap.add_argument('--micro',type=int,required=True);ap.add_argument('--batch',type=int,default=256)
    ap.add_argument('--epochs',type=int,default=3);ap.add_argument('--layers',type=int,default=36)
    ap.add_argument('--limit',type=int,default=0);ap.add_argument('--resume',action='store_true')
    ap.add_argument('--seed',type=int,default=4103);ap.add_argument('--lr',type=float,default=1.6e-5)
    ap.add_argument('--hlr',type=float,default=.00042)
    main(ap.parse_args())
