"""One causal Qwen pass for a state and a selected observation. The action
readout precedes the selected tool, and the live interface can omit that suffix.
No action-controller MLP bypasses Qwen in the LM variants.
"""
from defs41 import *
import math, socket, torch, random
from torch import nn
from torch.nn import functional as F
WIDTH=320
DTYPE=torch.float16
SLOTS=4
def init_seed(seed):
    random.seed(seed);torch.manual_seed(seed);np.random.seed(seed)
    torch.backends.cuda.matmul.allow_tf32=True
def is_lora(k):return k.endswith(('.a.weight','.b.weight')) and 'qwen.model.layers.' in k
def base41(device):
    from f1_train_neural_fovea_v2_sft_20gpu import RadioThinkFoveaV2LLM
    import fovea_v2_config as cfg
    rt=Path(os.environ['RUNTIME'])
    cfg.NODE_RUNTIME_MAP[socket.gethostname().split('.')[0]]={'base':str(rt/'base'),'rt':str(rt/'env')}
    m=RadioThinkFoveaV2LLM(rt/'encoder.pt',device,32,64.)
    assert m.encoder_sha256==cfg.FROZEN_FULL_ENCODER_SHA256
    sd=torch.load(rt/'grpo.pt',map_location='cpu',weights_only=True)
    assert set(sd)=={k for k,v in m.named_parameters() if v.requires_grad}
    m.load_trainable_state_dict(sd)
    del sd
    m.eval().requires_grad_(False)
    # The same frozen signal encoder and three-branch projector in every arm.
    return m
def lowrank_forward(self,x):
    # FP32 master weights. Small matmuls use the same tensor core type as base.
    # Recast, without merging the adapters or modifying the frozen weights.
    w=self.base(x)
    u=F.linear(x,self.a.weight.to(x.dtype))
    return w+F.linear(u,self.b.weight.to(x.dtype))*self.scaling
def configure_lora(m,nlayers=36,fast=True):
    from types import MethodType
    from f1_train_neural_fovea_v2_sft_20gpu import FP32LoRALinear
    for u in m.modules():
        if isinstance(u,FP32LoRALinear):
            u.drop_p=0.
            if fast:u.forward=MethodType(lowrank_forward,u)
    layers=m.qwen.model.layers
    assert len(layers)==36
    for i,block in enumerate(layers):
        for k,p in block.named_parameters():
            p.requires_grad_(i>=len(layers)-nlayers and k.endswith(('.a.weight','.b.weight')))
    assert sum(int(p.requires_grad) for p in m.parameters())==14*nlayers
    assert not any(p.requires_grad for p in m.encoder.parameters())
    assert not any(p.requires_grad for p in m.projector.parameters())
    assert all(is_lora(k) for k,p in m.named_parameters() if p.requires_grad)
def train_state(m):
    return {k:v.detach().cpu() for k,v in m.named_parameters() if v.requires_grad}
def load_partial(net,sd):
    own=dict(net.named_parameters())
    with torch.no_grad():
        for k,v in sd.items():
            assert own[k].shape==v.shape,k
            own[k].copy_(v)
def stat(m):
    counts={'frozen':0,'lora':0,'aux':0}
    for k,p in m.named_parameters():counts['frozen' if not p.requires_grad else 'lora' if is_lora(k) else 'aux']+=p.numel()
    return counts
def optim_sets(net,lr,hlr):
    lora=[];head=[]
    for k,p in net.named_parameters():
        if p.requires_grad:(lora if is_lora(k) else head).append(p)
    return [dict(params=g,lr=r,start_lr=r,weight_decay=.01) for g,r in [(lora,lr),(head,hlr)] if g]
class EvidenceTokens(nn.Module):
    def __init__(self,mu,std,dim,token_count=SLOTS,slots=4):
        super().__init__()
        self.register_buffer('mu',torch.as_tensor(mu,dtype=torch.float32))
        self.register_buffer('std',torch.as_tensor(std,dtype=torch.float32))
        self.slots=token_count
        self.encode=nn.Sequential(nn.Linear(mu.shape[1],192),nn.LayerNorm(192),nn.SiLU(),nn.Dropout(.04),
                        nn.Linear(192,dim*token_count,bias=False))
        self.kind=nn.Parameter(torch.randn(slots,token_count,dim)*.3)
        self.query=nn.Parameter(torch.randn(slots,1,dim)*.025)
        self.norm=nn.LayerNorm(dim)
    def forward(self,v,a):
        t=((v-self.mu[a])/self.std[a]).clamp(-7.,7.)
        x=self.encode(t).reshape(len(v),self.slots,-1)+self.kind[a]
        return torch.cat([.032*self.norm(x),self.query[a]],dim=1)
class RFBackbone(nn.Module):
    def __init__(self,dev,kind,task,nlayers,fast=True,net=None):
        super().__init__()
        self.kind=kind
        self.big=kind in ('lora','frozen')
        self.d=2560 if self.big else 256
        if self.big:
            orig=base41(dev) if net is None else net
            self.llm=orig
            configure_lora(orig,nlayers if kind=='lora' else 0,fast)
            task_ids=orig.tokenizer.encode('\n'+task,add_special_tokens=False)
            for name,ids in [('begin',orig.hdr_before_iq),('after',[orig.iq_end_id]+task_ids+orig.assistant_turn_ids)]:
                with torch.no_grad():v=orig.embed_mixed_tokens(torch.tensor([ids],device=dev)).detach()
                self.register_buffer(name,v,persistent=False)
        else:
            assert kind in ('small','smallrf')
            if kind=='smallrf':
                orig=base41(dev) if net is None else net
                self.encoder,self.projector=orig.encoder,orig.projector
                self.rfproj=nn.Sequential(nn.LayerNorm(2560),nn.Linear(2560,256))
            layer=nn.TransformerEncoderLayer(256,4,512,batch_first=True,dropout=.03,norm_first=True)
            self.small=nn.TransformerEncoder(layer,3,norm=nn.LayerNorm(256),enable_nested_tensor=False)
    @torch.no_grad()
    def rf_from_cached_tokens(self,rf_tokens):
        if self.kind=='small':return None
        if rf_tokens.ndim!=3 or rf_tokens.shape[1:]!=(81,2560):raise ValueError(tuple(rf_tokens.shape))
        return rf_tokens
    @torch.no_grad()
    def rf(self,iq,allow_preencoded=False):
        if self.kind=='small':return None
        if allow_preencoded:return self.rf_from_cached_tokens(iq)
        if iq.ndim!=3 or iq.shape[1:]!=(2,1024):raise ValueError(f'expected raw I/Q [N,2,1024], got {tuple(iq.shape)}')
        cond=iq.new_tensor([0.,0.,32768.,1.]).expand(len(iq),-1)
        if self.big:return self.llm.encode_rf_soft_tokens(iq,cond)
        from f1_train_neural_fovea_v2_sft_20gpu import RadioThinkFoveaV2LLM
        self.projector.eval()
        return RadioThinkFoveaV2LLM.encode_rf_soft_tokens(self,iq,cond)
    def forward(self,rf,t0,t1=None,rf2=None):
        n=len(t0)
        if self.big:
            first=[self.begin.expand(n,-1,-1),rf,self.after.expand(n,-1,-1),t0.half()]
            if t1 is not None:
                if rf2 is not None:first.append(rf2)
                first.append(t1.half())
            z=torch.cat(first,1)
            h=self.llm.qwen.model(inputs_embeds=z,use_cache=False,return_dict=True).last_hidden_state
        else:
            first=[t0]
            if rf is not None:first.insert(0,self.rfproj(rf.float())*.03)
            if t1 is not None:
                if rf2 is not None:first.append(self.rfproj(rf2.float())*.03)
                first.append(t1)
            z=torch.cat(first,dim=1)
            mask=torch.ones(z.size(1),z.size(1),device=z.device,dtype=torch.bool).triu_(1)
            h=self.small(z,mask=mask,is_causal=True)
        offset=0 if t1 is None else t1.shape[1]+(0 if rf2 is None else rf2.shape[1])
        return h[:,-1-offset].float(),None if t1 is None else h[:,-1].float()
class Q3(nn.Module):
    def __init__(self,dev,kind,mu,std,nlayers=36,fast=True,net=None):
        super().__init__()
        self.kind=kind
        self.rfnet=RFBackbone(dev,kind,'Estimate symbol rate, SNR, rolloff and frequency error. Select an observation.',nlayers,fast,net)
        d=self.rfnet.d
        self.tokens=EvidenceTokens(mu,std,d)
        self.norm=nn.LayerNorm(d)
        self.read=nn.Linear(d,8)
        self.action=nn.Linear(d,3)
        nn.init.normal_(self.read.weight,std=.025/math.sqrt(d));nn.init.zeros_(self.read.bias)
        nn.init.normal_(self.action.weight,std=.05/math.sqrt(d));nn.init.zeros_(self.action.bias)
        self.register_buffer('scale',torch.tensor(SCALE))
        self.register_buffer('lo',torch.tensor([0.,-20.,0.,-.005]))
        self.register_buffer('hi',torch.tensor([.5,35.,1.,.005]))
        self.register_buffer('width',torch.tensor([.006,1.25,.13,.00027]))
        self.register_buffer('prior',torch.tensor([0.,2.,-1.,2.]))
        self.register_buffer('value0',torch.tensor([.07,0.,.16]))
    def out(self,h,z,first=None,a=None):
        # Physical anchor, optional per-field combination and bounded neural correction.
        y=self.read(h)
        center=z[:,:4]
        if first is not None:
            gate=torch.sigmoid(y[:,4:]+self.prior[a,None])
            center=first+gate*(center-first)
        return torch.minimum(torch.maximum(center+self.width*torch.tanh(y[:,:4]),self.lo),self.hi)
    def forward(self,iq,z0,z1=None,a=None,return_h=False,allow_preencoded=False):
        b=len(z0);dev=z0.device
        t0=self.tokens(z0,torch.zeros(b,dtype=torch.long,device=dev))
        t1=None if z1 is None else self.tokens(z1,a)
        h0,h1=self.rfnet(self.rfnet.rf(iq,allow_preencoded=allow_preencoded),t0,t1)
        h=self.norm(h0)
        base=self.out(h,z0)
        values=self.action(h)*.19+self.value0
        pred=None if t1 is None else self.out(self.norm(h1),z1,base,a)
        if return_h:return base,values,pred,h
        return base,values,pred
def error3(p,y,scale):
    mask=torch.ones_like(y[:,:4]);mask[:,2]=y[:,4]
    return ((p-y[:,:4]).abs()*mask/scale).sum(-1)/mask.sum(-1)
def objective3(preds,y,gain,scale):
    base,values,new=preds
    # Each field in train-MAD units, missing rolloff excluded. All action labels
    # are counterfactual measured gain, observable only when fitting.
    a=error3(base,y,scale).mean();b=error3(new,y,scale).mean()
    v=((values-gain.clamp(-1.5,1.5))**2).mean()
    return .5*(a+b)+2.*v,torch.stack([a,b,v]).detach()
