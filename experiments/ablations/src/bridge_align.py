"""Independent, first-turn training experiment at the RadioBridge alignment stage.
No downstream adapters or physical candidate shortcuts. Fixed seeds, same immutable training manifest.
"""
from sync41 import *
from f1_train_neural_fovea_v2_sft_20gpu import RadioThinkFoveaV2LLM,build_fovea_v2_sft_optimizer
import fovea_v2_config as cfg
from contextlib import nullcontext
from torch.nn.parallel import DistributedDataParallel as DDP
import argparse,socket,intervention
from types import MethodType
REPEAT=int(os.getenv('RT_STUDY','1'))
assert REPEAT in (1,2)
PLAN=R/'config'/('alignment_study.json' if REPEAT==1 else 'alignment_repeat.json')
ALIGN_PREFIX='alignment_' if REPEAT==1 else 'alignment_r2_'
ALIGN_EVAL='align' if REPEAT==1 else 'align2'
DS=json.loads(PLAN.read_text())
PREP=A/'align'
POOL=Path(os.environ['RT_RUN_DIR'])/'cache/fovea_iq_pool.npy'
PROMPTS={
 1:'Deconstruct 3-level modulation hierarchy (Scheme -> Family -> Order) with low-SNR identifiability deferral.',
 3:'Estimate normalized symbol rate, fine CFO, rolloff factor, and in-band SNR using physical bin tokens.',
 4:'Estimate off-center carrier offset fc_norm and occupied bandwidth bw_norm, and trigger deterministic DSP recovery.'}
def prefix_text(t):
    return '[PHY] fs=UNKNOWN; clk=0; N=32768; rms=1.0000\n[TASK] '+PROMPTS[t]
def conditions(x):return x.new_tensor([0.,0.,32768.,1.]).expand(len(x),-1)
def model_for(dev,name):
    assert name in DS['arms']
    init_seed(DS['weight_seed'])
    os.environ['RT_ABL']=name
    rt=Path(os.environ['RUNTIME'])
    cfg.NODE_RUNTIME_MAP[socket.gethostname().split('.')[0]]={'base':str(rt/'base'),'rt':str(rt/'env')}
    m=RadioThinkFoveaV2LLM(rt/'encoder.pt',dev,32,64.)
    assert m.encoder_sha256==cfg.FROZEN_FULL_ENCODER_SHA256
    # Use the standard architecture and a common fresh LoRA/projector. No warm-start.
    if name in intervention.FEATURES:intervention.attach(m.projector)
    if name in intervention.RANGES:
        encode=m.encode_rf_soft_tokens
        def encode_masked(self,iq,cond):return intervention.mask_rf(encode(iq,cond))
        m.encode_rf_soft_tokens=MethodType(encode_masked,m)
    assert sum(p.numel() for p in m.parameters() if p.requires_grad)==117364981
    assert not any(p.requires_grad for p in m.encoder.parameters())
    return m
def digest_model(m):
    h=hashlib.sha256()
    for k,v in m.trainable_state_dict().items():
        h.update(k.encode());h.update(v.numpy().tobytes())
    return h.hexdigest()
def training_data(m):
    meta=json.loads((PREP/'manifest.json').read_text())
    assert sha(PREP/'manifest.json')==DS['cache_sha'] and sha(PREP/'design.npy')==DS['rows_sha']
    pref={k:np.array(m.build_prompt1_ids(prefix_text(k)),np.int64) for k in PROMPTS}
    design=np.load(PREP/'design.npy')
    return pref,design,np.load(PREP/'seqs.npy',mmap_mode='r'),np.load(POOL,mmap_mode='r')
def make_batch(data,rows,m,dev):
    pref,design,seq,pool=data
    b=len(rows)
    lens=[len(pref[t])+n for j,t,iq,first,n in rows]
    length=max(lens)
    prompts=np.full((b,length),m.pad_id,np.int64)
    att=np.zeros_like(prompts,bool);sup=att.copy()
    col=[]
    for r,((ix,t,pos,st,n),size) in enumerate(zip(rows,lens)):
        start=length-size
        prompts[r,start:-n]=pref[t]
        prompts[r,-n:]=seq[st:st+n]
        att[r,start:]=True;sup[r,-n:]=True
        col.append(start+len(m.hdr_before_iq))
    inp=torch.as_tensor(pool[rows[:,2]].astype('f4'),device=dev)
    c=conditions(inp)
    ptr=torch.as_tensor(col,device=dev)
    args=(inp,c,inp,c,torch.zeros(b,dtype=torch.bool,device=dev),torch.as_tensor(prompts,device=dev),
          torch.as_tensor(att,device=dev),torch.as_tensor(sup,device=dev),ptr,torch.zeros_like(ptr))
    return args
def main(args):
    rank,world,dev=start()
    assert 80%(args.micro*world)==0
    acc=80//(args.micro*world)
    d=(R/'tests' if args.trial else W)/(ALIGN_PREFIX+args.arm)
    if rank==0:
        d.mkdir(exist_ok=args.resume)
        assert not (d/'done.json').exists()
    barrier()
    m=model_for(dev,args.arm)
    data=training_data(m);pref,design,seq,pool=data
    if rank==0:
        assert sha(PREP/'seqs.npy')==json.loads((PREP/'manifest.json').read_text())['data']['seqs']['hash']
        assert sha(POOL)==DS['pool_sha']
    sync=DDP(m,device_ids=[rank],broadcast_buffers=False,find_unused_parameters=False,gradient_as_bucket_view=True) if world>1 else m
    start_h=digest_model(m) if rank==0 else None
    opt=build_fovea_v2_sft_optimizer(m)
    scaler=torch.amp.GradScaler('cuda',init_scale=64.,growth_interval=1000)
    steps=DS['steps'];assert len(design)==steps*80
    warm=max(4,int(.05*steps))
    info=dict(design=sha(PLAN),arm=args.arm,init=start_h,train=DS['rows_sha'],world=world,micro=args.micro,
              seed=DS['weight_seed'],global_batch=80,trial=args.trial,encoder=m.encoder_sha256,params=stat(m),
              neutral_prompt={j:prefix_text(j) for j in PROMPTS},host=socket.gethostname(),source=sha(Path(__file__)))
    if rank==0:dump(d/'meta.json',info);print('READY',info,flush=True)
    trainable=[p for p in m.parameters() if p.requires_grad]
    first=0;skips=0;history=[]
    if args.resume:
        obj=torch.load(d/'recovery.pt',map_location='cpu',weights_only=True)
        assert obj['arm']==args.arm and obj['world']==world and obj['plan']==sha(PLAN)
        m.load_trainable_state_dict(obj['model']);opt.load_state_dict(obj['opt']);scaler.load_state_dict(obj['scaler'])
        first=obj['step'];skips=obj['skips'];history=obj['history'];del obj
    start_time=time.time()
    sync.train();m.encoder.eval()
    for step in range(first+1,(args.trial or steps)+1):
        # Reproducible dropout masks conditional on step and rank, including safe resume.
        torch.cuda.manual_seed(707*step+rank+DS.get('dropout_offset',0))
        batch=design[(step-1)*80:step*80]
        total=int(batch[:,4].sum())
        factor=step/warm if step<=warm else .1+.45*(1.+math.cos(math.pi*(step-warm)/(steps-warm)))
        for pg in opt.param_groups:pg['lr']=factor*pg['base_lr']
        opt.zero_grad(set_to_none=True)
        tally=torch.zeros(2,device=dev,dtype=torch.float64)
        for rep in range(acc):
            start_idx=(rep*world+rank)*args.micro
            b=batch[start_idx:start_idx+args.micro]
            batch_tensors=make_batch(data,b,m,dev)
            with (sync.no_sync() if world>1 and rep<acc-1 else nullcontext()):
                with torch.autocast('cuda',dtype=torch.float16):
                    loss_sum,n,_=sync(*batch_tensors)
                tally[0]+=loss_sum.detach();tally[1]+=n
                scaler.scale(loss_sum*(world/total)).backward()
        if world>1:dist.all_reduce(tally)
        assert int(tally[1].item())==total and torch.isfinite(tally[0])
        scaler.unscale_(opt)
        norm=torch.nn.utils.clip_grad_norm_(trainable,1.)
        finite=torch.isfinite(norm).item()
        if step==1 or step==5:
            grads={}
            for g in ['fourier','cyclic']:
                grad=sum(float(p.grad.abs().sum()) for k,p in m.projector.named_parameters() if k.startswith(g+'_') and p.grad is not None)
                grads[g]=grad
                blocked=args.arm in (('no_psd','no_spectra') if g=='fourier' else ('no_cyc','no_spectra'))
                if finite:assert (grad==0)==blocked,(args.arm,g,grad)
            if rank==0:
                print('BRANCH_GRADS',step,grads,flush=True)
                if finite:dump(d/'checked.json',dict(step=step,absolute_gradient_sums=grads))
        scaler.step(opt);scaler.update()
        skips+=int(not finite)
        assert skips<=max(8,step//50)
        if step==1 or step%20==0 or step in [steps,args.trial]:
            sec=time.time()-start_time
            row=dict(step=step,nll=float(tally[0].item()/total),skipped=skips,peak_gib=round(torch.cuda.max_memory_allocated()/2**30,2),
                     sps=round(80*(step-first)/sec,2),seconds=round(sec,2))
            history.append(row)
            if rank==0:print('ALIGN',row,flush=True);dump(d/'history.json',history)
        if step%400==0 and step<steps and not args.trial:
            if rank==0:
                atomic_pt(dict(arm=args.arm,world=world,plan=sha(PLAN),model=m.trainable_state_dict(),step=step,skips=skips,history=history,opt=opt.state_dict(),scaler=scaler.state_dict()),d/'recovery.pt')
            barrier()
    if rank==0:
        if not args.trial:
            atomic_pt(dict(arm=args.arm,plan=sha(PLAN),step=steps,model=m.trainable_state_dict()),d/'final.pt')
            dump(d/'done.json',dict(sha256=sha(d/'final.pt'),seconds=time.time()-start_time,steps=steps,skips=skips,init=start_h))
        print('DONE',args.arm,flush=True)
    barrier();end(world)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('arm');p.add_argument('--micro',type=int,default=4)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--trial',type=int,default=0)
    main(p.parse_args())
