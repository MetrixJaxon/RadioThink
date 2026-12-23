"""Offline value-of-observation and per-field revision acceptance.
Route reads only the first observation. Accept reads only the purchased view.
"""
import numpy as np, torch
import torch.nn as nn
from reader import unit,Residual,EvidenceReader,per_target,norm_stats
from data import ACTIONS,COL,R,S
def normalized(v,scale):return (v/scale).clamp(-40,40)
def cheap_input(x,z,mode,scale):
    f=[normalized(z,scale)]
    if mode!='neural':
        b=x[:,COL['base']]
        f.extend([b,normalized(b[:,:4]-z,scale)])
    if mode!='physics':
        p=x[:,COL['posterior']]
        f.extend([p[:,:40],normalized(p[:,:4]-z,scale)])
    return torch.cat(f,1)
def revision_input(x,base,updated,a,mode,scale):
    # Output includes only the evidence for action a. No unqueried feature, y, SNR stratum
    # or target hardware variable can enter either network.
    c=cheap_input(x,base,mode,scale)
    return torch.cat([c,x[:,COL[ACTIONS[a]]],normalized(updated,scale),
                      normalized(updated-base,scale),normalized(abs(updated-base),scale)],dim=1)
class RiskModel(nn.Module):
    def __init__(self,n,d):
        super().__init__()
        self.body=nn.Sequential(unit(n,128,.1),Residual(128,.10),nn.Linear(128,d))
        self.register_buffer('mu',torch.zeros(n));self.register_buffer('sd',torch.ones(n))
        self.register_buffer('loc',torch.zeros(d));self.register_buffer('amp',torch.ones(d))
    def forward(self,f):
        return self.body(((f-self.mu)/self.sd).clamp(-6,6))*self.amp+self.loc
class Controller(nn.Module):
    def __init__(self,mode):
        super().__init__();self.mode=mode
        self.register_buffer('scale',torch.ones(4))
        d=4+229+44*int(mode!='physics')
        self.route=RiskModel(d,3)
        self.accept=nn.ModuleList([RiskModel(d+COL[a].stop-COL[a].start+12,4) for a in ACTIONS[1:]])
    def values(self,x,base):
        return self.route(cheap_input(x,base,self.mode,self.scale))
    def gain(self,x,base,candidate,a):
        return self.accept[a-1](revision_input(x,base,candidate,a,self.mode,self.scale))
    def verify(self,x,base,candidate,a):
        gain=self.gain(x,base,candidate,a)
        return torch.where(gain>0.,candidate,base)
def pick(value,available,price):
    # value columns represent CYCLE, CALIBRATE and TIME respectively, in that order.
    if available not in (2,3):raise ValueError('invalid action set')
    val,idx=value[:,:available].max(1)
    idx=idx+1
    return torch.where(val>float(price),idx,torch.zeros_like(idx))
def load_policy(file,device):
    blob=torch.load(file,map_location='cpu',weights_only=True)
    net=Controller(blob['mode']);net.load_state_dict(blob['model'])
    return net.to(device).eval(),blob['thresholds']
@torch.no_grad()
def estimate(readers,x,actions):
    return torch.stack([m(x,actions) for m in readers]).mean(0)
@torch.no_grad()
def act(readers,ctrl,x,threshold,has_time,observe):
    """Initiate actions lazily. The callback is never called for STOP rows."""
    y0=estimate(readers,x,[0])[:,0]
    value=ctrl.values(x,y0);a=pick(value,3 if has_time else 2,threshold)
    output=y0.clone()
    proposed=y0.clone()
    mask=torch.zeros_like(output,dtype=torch.bool)
    accept_value=torch.zeros_like(output)
    for k in (1,2,3):
        j=torch.where(a==k)[0]
        if not len(j):continue
        xin=x[j].clone()
        view=observe(k,j)
        xin[:,COL[ACTIONS[k]]]=view
        update=estimate(readers,xin,[k])[:,0]
        gain=ctrl.gain(xin,y0[j],update,k)
        proposed[j]=update;mask[j]=gain>0;accept_value[j]=gain
        output[j]=torch.where(gain>0,update,y0[j])
    return dict(pred=output,base=y0,proposal=proposed,accepted=mask,action=a,
        predicted_utility=value,field_gain=accept_value)

