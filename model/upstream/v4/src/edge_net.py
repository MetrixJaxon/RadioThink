"""Spectral verification of a frozen T3 estimate. For single-window use only."""
import torch
from torch import nn
import numpy as np
from pathlib import Path
from edge_features import evidence
F=Path(__file__).resolve().parents[1]/'refined'
BRANCH=('base','cycle','no_cross','no_harmonics')
class Edge(nn.Module):
    def __init__(self,branch):
        super().__init__()
        assert branch in BRANCH
        self.branch=branch
        self.base=(branch=='base')
        self.harmonics=branch in ('cycle','no_cross')
        channels=(6 if self.base else (12 if branch=='no_cross' else 20))
        scalars=14 if self.base else (56 if self.harmonics else 32)
        self.register_buffer('mu',torch.zeros(1,channels,1));self.register_buffer('std',torch.ones(1,channels,1))
        self.register_buffer('cen',torch.zeros(1,scalars));self.register_buffer('sd',torch.ones(1,scalars))
        self.register_buffer('coord',torch.linspace(-1,1,64).view(1,1,-1))
        self.conv=nn.Sequential(nn.Conv1d(channels+1,32,5,padding=2),nn.SiLU(),
                                nn.Conv1d(32,48,5,stride=2,padding=2),nn.SiLU(),
                                nn.Conv1d(48,64,5,stride=2,padding=2),nn.SiLU(),
                                nn.Conv1d(64,64,5,stride=2,padding=2),nn.SiLU(),nn.Flatten(),
                                nn.Linear(512,128),nn.LayerNorm(128),nn.SiLU())
        self.head=nn.Sequential(nn.Linear(scalars,96),nn.LayerNorm(96),nn.SiLU(),nn.Linear(96,96),nn.SiLU())
        self.tail=nn.Sequential(nn.Linear(224,160),nn.LayerNorm(160),nn.SiLU(),nn.Dropout(.095),
                                nn.Linear(160,96),nn.SiLU(),nn.Linear(96,14))
    def select(self,p,a):
        if self.branch=='no_cross':
            p=p[:,:12]
            a=torch.cat([a[:,:20],torch.zeros_like(a[:,20:26]),a[:,26:]],1)
        if self.branch=='no_harmonics':a=a[:,:32]
        return p,a
    @torch.no_grad()
    def fit_norm(self,p,a):
        p,a=self.select(p,a)
        self.std,self.mu=torch.std_mean(p,(0,2),keepdim=True)
        self.sd,self.cen=torch.std_mean(a,0,keepdim=True)
        self.std.clamp_min_(1.e-6);self.sd.clamp_min_(1.e-7)
    def forward(self,p,a):
        p,a=self.select(p,a)
        z=((p-self.mu)/self.std).clamp(-7.,7.)
        v=((a-self.cen)/self.sd).clamp(-7.,7.)
        feat=self.conv(torch.cat([z,self.coord.expand(len(a),-1,-1)],1))
        s=self.tail(torch.cat([feat,self.head(v)],1))
        rate=a[:,0]+.017*torch.tanh(s[:,0])
        if not self.base:
            gate=torch.sigmoid(s[:,1])
            rate=(1.-gate)*rate+gate*a[:,19]
        snr=a[:,1]+4*torch.tanh(s[:,2])
        # Absolute and residual estimates, fused using a learned confidence.
        gate=torch.sigmoid(s[:,3])
        alpha=gate*torch.sigmoid(s[:,4])+(1.-gate)*(a[:,2]+.42*torch.tanh(s[:,5]))
        if self.harmonics:
            candidates=torch.cat([a[:,3:4],a[:,32::4],torch.zeros_like(a[:,3:4])],1)
            cfo=(candidates*torch.softmax(s[:,6:14],1)).sum(1)
        else:cfo=a[:,3]+.00042*torch.tanh(s[:,6])
        return torch.stack([rate.clamp(.001,.5),snr.clamp(-20.,35.),alpha.clamp(0.,1.),cfo.clamp(-.005,.005)],1)
def models(mode,branch,device):
    mods=[]
    for j in range(3):
        obj=torch.load(F/'weights'/('%s_%s_%d'%(mode,branch,j))/'best.pt',map_location='cpu',weights_only=True)
        assert obj['mode']==mode and obj['branch']==branch
        m=Edge(branch)
        m.load_state_dict(obj['model'])
        mods.append(m.to(device).eval())
    return mods
@torch.inference_mode()
def average(mods,x,a):return torch.stack([m(x,a) for m in mods]).mean(0)

