"""v4: value-of-observation routing on the frozen Qwen context.
No dataset identifier, RMS, hardware label or target label is a model input.
"""
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from data import COL,CUT,GROUPS,ACTIONS
import numpy as np
MODELS=('fusion','physics','posterior','neural')
LOW=[0.,-20.,0.,-.005];HIGH=[.5,35.,1.,.005]
def clamp_est(x):
    return torch.minimum(torch.maximum(x,x.new_tensor(LOW)),x.new_tensor(HIGH))
def norm_stats(x):
    mu=x.mean(0);sd=x.std(0).clamp_min(1.e-7)
    return mu,sd
def scale_y(y):
    # Determine all units from source-training labels only, ignoring undefined alpha.
    s=[]
    for k in range(4):
        v=y[:,k] if k!=2 else y[y[:,4]>.5,2]
        s.append((v-v.median()).abs().median().clamp_min(1.e-7))
    return torch.stack(s)
def per_target(y,p,scale):
    # p [B,A,4], y [B,5]
    v=torch.ones_like(y[:,:4]);v[:,2]=y[:,4]
    return (y[:,None,:4]-p).abs()/scale*(v/v.sum(1,keepdim=True))[:,None,:]
def unit(n,m,drop=.05):
    return nn.Sequential(nn.Linear(n,m),nn.LayerNorm(m),nn.SiLU(),nn.Dropout(drop))
class Residual(nn.Module):
    def __init__(self,n,p=.06):
        super().__init__()
        self.f=nn.Sequential(unit(n,n,p),nn.Linear(n,n),nn.LayerNorm(n))
    def forward(self,x):
        return F.silu(x+.45*self.f(x))
class Expert(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.net=nn.Sequential(unit(n,192),Residual(192),Residual(192),nn.Linear(192,4*10))
    def forward(self,context,values,available):
        stats=self.net(context).reshape(len(context),4,10)
        logits=stats[:,:,:8].masked_fill(~available,-1.e4)
        w=logits.softmax(-1)
        # Candidate #7 is the unconstrained learned prediction.
        lb=stats.new_tensor(LOW);ub=stats.new_tensor(HIGH)
        free=lb+(ub-lb)*torch.sigmoid(stats[:,:,8])
        pred=(values*w[:,:,:7]).sum(-1)+w[:,:,7]*free
        delta=stats[:,:,9].tanh()*stats.new_tensor([.024,4.,.25,.001])
        return torch.minimum(torch.maximum(pred+delta,lb),ub)
class EvidenceReader(nn.Module):
    """One head per tool, a shared encoding of cheap evidence and/or v3 posterior features."""
    def __init__(self,mode):
        super().__init__()
        assert mode in MODELS
        self.mode=mode
        self.need_cheap=mode!='neural';self.need_post=mode!='physics';self.need_hidden=mode in ('neural','fusion')
        self.nact=4 if self.need_cheap else 1
        self.register_buffer('mu',torch.zeros(CUT[-1])); self.register_buffer('std',torch.ones(CUT[-1]))
        self.register_buffer('scale',torch.ones(4))
        n=0
        if self.need_cheap:
            self.cheap=unit(225,144,.035);n+=144
        if self.need_post:
            self.post=unit(168,80,.04);n+=80
        if self.need_hidden:
            self.hidden=nn.Sequential(nn.Dropout(.25),unit(2560,128,.17));n+=128
        self.shared=nn.Sequential(unit(n,192),Residual(192))
        self.obs=nn.ModuleList([unit(COL[name].stop-COL[name].start,128,.025) for name in ACTIONS[1:self.nact]])
        self.readout=nn.ModuleList([Expert(192 if a==0 else 320) for a in range(self.nact)])
    def norm(self,x,k):
        s=COL[k];return ((x[:,s]-self.mu[s])/self.std[s]).clamp(-7.,7.)
    def context(self,x):
        c=[]
        if self.need_cheap:c.append(self.cheap(self.norm(x,'base')))
        if self.need_post:c.append(self.post(self.norm(x,'posterior')))
        if self.need_hidden:c.append(self.hidden(self.norm(x,'hidden')))
        return self.shared(torch.cat(c,1))
    def candidates(self,x,a):
        n=len(x);values=x.new_zeros((n,4,7))
        valid=torch.zeros((n,4,8),device=x.device,dtype=torch.bool);valid[:,:,7]=True
        if self.need_post:
            post=x[:,COL['posterior']]
            values[:,:,0]=post[:,:4];valid[:,:,0]=post[:,4:8]>.5
        if self.need_cheap:
            base=x[:,COL['base']]
            values[:,:,1]=base[:,:4];valid[:,:,1]=True
            values[:,0,2]=base[:,10].clamp(0,.5);valid[:,0,2]=True
            values[:,1,2]=base[:,1]+10*torch.log10(1+base[:,2]);valid[:,1,2]=True
            values[:,2,2]=.5;values[:,3,2]=0.;valid[:,2:,2]=True
            if a==2:
                cv=x[:,COL['calibrate']]
                values[:,:,3]=cv[:,:4];valid[:,:,3]=True
            if a in (1,3):
                cv=x[:,COL[ACTIONS[a]]]
                # Peak estimates, local coloured-background correction and
                # CFO estimates (2nd, 4th power methods).
                values[:,0,3]=cv[:,0];values[:,0,4]=cv[:,3];values[:,0,5]=cv[:,9];values[:,0,6]=cv[:,15]
                valid[:,0,3:7]=True
                values[:,3,3]=cv[:,33];values[:,3,4]=cv[:,36];valid[:,3,3:5]=True
                if a==3:
                    values[:,1:,6]=cv[:,92:95];valid[:,1:,6]=True
        return values,valid
    def branch(self,x,stem,a):
        z=stem if a==0 else torch.cat([stem,self.obs[a-1](self.norm(x,ACTIONS[a]))],1)
        return self.readout[a](z,*self.candidates(x,a))
    def forward(self,x,actions=None):
        if actions is None:actions=range(self.nact)
        stem=self.context(x)
        return torch.stack([self.branch(x,stem,a) for a in actions],1)
def load_reader(filename,device):
    bundle=torch.load(filename,map_location='cpu',weights_only=True)
    net=EvidenceReader(bundle['mode']);net.load_state_dict(bundle['model'],strict=True)
    return net.to(device).eval()

