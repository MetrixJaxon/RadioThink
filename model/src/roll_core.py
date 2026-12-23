"""Inference and measurement of counterfactuals after supervised training.
With a Qwen model the first view is computed once, then its immutable KV
prefix is reused by the second view. The prefix API cannot accept paid evidence.
"""
from net41 import *
from q4 import Q4,K,J,flat4
import copy
def get_sft(run,task,dev,allow_trial=False):
    w=W/run
    c=json.loads((w/'done.json').read_text())
    assert c['sha256']==sha(w/'best.pt')
    if not allow_trial:assert not c.get('smoke',False) and not run.startswith('trial')
    blob=torch.load(w/'best.pt',map_location='cpu',weights_only=True)
    opts=blob['meta']['args']
    path=R/('config/stats%d.npz'%task);assert sha(path)==blob['meta']['norm_hash']
    with np.load(path) as u:
        net=(Q3 if task==3 else Q4)(dev,opts['kind'],u['mu'],u['std'],opts.get('layers',36)).to(dev)
    assert set(blob['model'])=={k for k,v in net.named_parameters() if v.requires_grad}
    load_partial(net,blob['model'])
    return net.eval().requires_grad_(False),blob['score']
def decoder(net):return net.rfnet.llm.qwen.model
class LastPolicy(nn.Module):
    """Branch at Qwen block 36 after attention. Shared frozen prefix and SFT
    value/correction pathways. Only the policy uses the updated last MLP LoRA.
    """
    def __init__(self,net,task,train_tail=True):
        super().__init__()
        self.task=task
        block=decoder(net).layers[-1]
        self.post=copy.deepcopy(block.post_attention_layernorm)
        self.ff=copy.deepcopy(block.mlp)
        self.out=copy.deepcopy(decoder(net).norm)
        self.norm=copy.deepcopy(net.norm)
        self.action=copy.deepcopy(net.action if task==3 else net.gain)
        if task==3:self.register_buffer('value0',net.value0.detach().clone())
        self.requires_grad_(False);self.action.requires_grad_(True)
        if train_tail:
            for k,p in self.ff.named_parameters():
                if k.endswith(('.a.weight','.b.weight')):p.requires_grad_(True)
            assert sum(p.requires_grad for p in self.ff.parameters())==6
    def forward(self,residual):
        z=residual.half()
        y=self.out(z+self.ff(self.post(z)))
        u=self.action(self.norm(y.float()))
        return u*.19+self.value0 if self.task==3 else u*.125+.06
def get_policy(run,net,task,dev):
    c=json.loads((W/run/'done.json').read_text());assert c['sha256']==sha(W/run/'best.pt')
    obj=torch.load(W/run/'best.pt',map_location='cpu',weights_only=True)
    assert obj['task']==task and obj['parent_hash']==c['parent_hash']
    m=LastPolicy(net,task,obj['tail']).to(dev)
    assert set(obj['model'])=={k for k,v in m.named_parameters() if v.requires_grad}
    load_partial(m,obj['model'])
    return m.eval().requires_grad_(False),obj['score']
@torch.no_grad()
def prefix(net,iq,z0,allow_preencoded=False):
    assert net.rfnet.big and not net.training
    n=len(iq);rf=net.rfnet
    ids=torch.zeros(n,device=iq.device,dtype=torch.long)
    em=torch.cat([rf.begin.expand(n,-1,-1),rf.rf(iq,allow_preencoded=allow_preencoded),rf.after.expand(n,-1,-1),net.tokens(z0,ids).half()],1)
    save=[]
    def hook(_module,args):save.append(args[0][:,-1].contiguous())
    h=decoder(net).layers[-1].post_attention_layernorm.register_forward_pre_hook(hook)
    try:o=decoder(net)(inputs_embeds=em,use_cache=True,return_dict=True)
    finally:h.remove()
    assert len(save)==1 and o.past_key_values.get_seq_length()==em.shape[1]
    return o.last_hidden_state[:,-1].float(),o.past_key_values,save[0]
@torch.no_grad()
def suffix(net,cache,z1,action,x2=None,allow_preencoded=False):
    parts=[net.tokens(z1,action).half()]
    if x2 is not None:parts.insert(0,net.rfnet.rf(x2,allow_preencoded=allow_preencoded))
    emb=torch.cat(parts,1)
    out=decoder(net)(inputs_embeds=emb,use_cache=True,past_key_values=cache,return_dict=True)
    return out.last_hidden_state[:,-1].float()
@torch.no_grad()
def first3(net,iq,z0,allow_preencoded=False):
    h,cache,state=prefix(net,iq,z0,allow_preencoded=allow_preencoded)
    h=net.norm(h)
    return net.out(h,z0),net.action(h)*.19+net.value0,cache,state
@torch.no_grad()
def all3(net,iq,z,allow_preencoded=False):
    n=len(iq);k=z.shape[1]-1
    assert k in (2,3)
    if not net.rfnet.big:
        pot=[]
        for j in range(1,k+1):
            a=torch.full((n,),j,device=z.device,dtype=torch.long)
            base,v,new=net(iq,z[:,0],z[:,j],a,allow_preencoded=allow_preencoded)
            if not pot:pot.append(base)
            pot.append(new)
        return dict(pred=torch.stack(pot,1),values=v)
    base,v,kv,state=first3(net,iq,z[:,0],allow_preencoded=allow_preencoded)
    a=torch.arange(1,k+1,device=z.device).repeat(n)
    kv.batch_repeat_interleave(k)
    view=z[:,1:].reshape(n*k,-1)
    aft=net.norm(suffix(net,kv,view,a,allow_preencoded=allow_preencoded))
    pred=net.out(aft,view,base.repeat_interleave(k,0),a).reshape(n,k,4)
    return dict(pred=torch.cat([base[:,None],pred],1),values=v,state=state)
@torch.no_grad()
def first4(net,x,z0,allow_preencoded=False):
    h,kv,res=prefix(net,x,z0,allow_preencoded=allow_preencoded)
    q,b=net.decode(h,z0[:,1])
    v=net.gain(net.norm(h))[:,0]*.125+.06
    return q[:,:K],b,v,kv,res
@torch.no_grad()
def all4(net,x,z0,iq2,z1,allow_preencoded=False):
    if not net.rfnet.big:return dict(flat=flat4(net(x,z0,iq2,z1,allow_preencoded=allow_preencoded)))
    q,b,v,kv,res=first4(net,x,z0,allow_preencoded=allow_preencoded)
    a=torch.ones(len(x),device=x.device,dtype=torch.long)
    h=suffix(net,kv,z1,a,iq2,allow_preencoded=allow_preencoded)
    q1,b1=net.decode(h,z0[:,1])
    return dict(flat=flat4((q,b,v,q1,b1)),state=res)
def npbatch(d):return {k:v.detach().cpu().numpy() for k,v in d.items()}
def concat_np(rows):
    out={k:np.concatenate([row[k] for row in rows]) for k in rows[0]}
    assert all(np.isfinite(x).all() for x in out.values())
    return out
