"""Synchronous local-NCCL data parallelism, FP32 gradient reduction once per
effective batch. Each host in the experiment is a different treatment/seed.
"""
from defs41 import *
from net41 import *
import datetime,torch.distributed as dist
from torch._utils import _flatten_dense_tensors as flatten, _unflatten_dense_tensors as unflatten
def start():
    rank=int(os.getenv('LOCAL_RANK',0));world=int(os.getenv('WORLD_SIZE',1))
    torch.cuda.set_device(rank);dev=torch.device('cuda',rank)
    if world>1:dist.init_process_group('nccl',timeout=datetime.timedelta(minutes=20),device_id=dev)
    return rank,world,dev
def end(world):
    if world>1:dist.destroy_process_group()
def barrier():
    if dist.is_initialized():dist.barrier()
def avg(t):
    if dist.is_initialized():
        dist.all_reduce(t);t/=dist.get_world_size()
    return t
def together(t):
    if not dist.is_initialized():return t
    out=torch.empty((len(t)*dist.get_world_size(),*t.shape[1:]),device=t.device,dtype=t.dtype)
    dist.all_gather_into_tensor(out,t.contiguous())
    return out
def announce(rank,*msg):
    if not rank:print(*msg,flush=True)
def atomic_pt(src,dest):
    tmp=dest.with_suffix('.partial');torch.save(src,tmp);tmp.replace(dest)
def lr_set(opt,s,steps,warm=100,final=.08):
    k=min(1.,(s+1.)/warm)
    eta=k*(final+(1.-final)*.5*(1.+math.cos(math.pi*max(0,s-warm)/max(1,steps-warm))))
    for g in opt.param_groups:g['lr']=g['start_lr']*eta
@torch.no_grad()
def synchronize(params):
    if not dist.is_initialized():return
    pp=[p.data for p in params]
    flat=flatten(pp);dist.broadcast(flat,0);torch._foreach_copy_(pp,unflatten(flat,pp))
@torch.no_grad()
def check_sync(params):
    if not dist.is_initialized():return 0.
    # Every trainable value must match rank 0, not just an aggregate.
    pp=[p.data for p in params];flat=flatten(pp);ref=flat.clone()
    dist.broadcast(ref,0);v=(ref-flat).abs().max()
    dist.all_reduce(v,op=dist.ReduceOp.MAX)
    assert v.item()==0.
    return float(v)
def reduce_grads(opt,params,scale,clip=1.):
    grads=[p.grad for p in params]
    assert all(g is not None and g.dtype==torch.float32 for g in grads)
    full=flatten(grads)
    if dist.is_initialized():dist.all_reduce(full);full.mul_(1./dist.get_world_size())
    full.mul_(1./scale)
    norm=full.norm(2)
    if not torch.isfinite(norm):
        opt.zero_grad(set_to_none=True)
        return None
    full.mul_((clip/(norm+1.e-6)).clamp(max=1.))
    torch._foreach_copy_(grads,unflatten(full,grads))
    opt.step();return norm
def epoch_order(n,batch,seed,ep):
    rg=np.random.default_rng(seed+ep*7531)
    ids=rg.permutation(n)
    need=(-len(ids))%batch
    if need:ids=np.concatenate([ids,ids[:need]])
    return ids.reshape(-1,batch)
def record(path,info):
    with path.open('a') as f:f.write(json.dumps(info,allow_nan=False)+'\n')
def lock_dirs(run,resume,rank):
    w=W/run
    if rank==0:
        w.mkdir(exist_ok=resume)
        if (w/'done.json').exists():raise RuntimeError('already complete')
    barrier()
    return w
def update_audit(m):
    return {k:v.detach().clone() for k,v in m.named_parameters() if v.requires_grad and is_lora(k) and '.self_attn.q_proj.b.weight' in k}
def audit(m,watch):
    out={k:float((p-watch[k]).norm()) for k,p in m.named_parameters() if k in watch}
    assert all(x>0. for x in out.values())
    assert all(p.grad is None for p in m.parameters() if not p.requires_grad)
    return out
