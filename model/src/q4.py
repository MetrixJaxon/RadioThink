"""T4 LoRA. First decide on the original IQ. Second view re-encodes a
deterministically derotated and filtered copy. Carrier choice is discrete:
averaging incoherent frequency hypotheses would destroy waveform coherence.
"""
from net41 import *
from t4phy41 import K,J,ALL
class Q4(nn.Module):
    def __init__(self,dev,kind,mu,std,nlayers=36,net=None):
        super().__init__()
        self.kind=kind
        self.rfnet=RFBackbone(dev,kind,'Estimate carrier and bandwidth. Decide whether to inspect the centered band.',nlayers,True,net)
        d=self.rfnet.d
        self.tokens=EvidenceTokens(mu,std,d,token_count=6,slots=2)
        self.norm=nn.LayerNorm(d)
        self.quality=nn.Linear(d,J)
        self.width=nn.Linear(d,1)
        self.gain=nn.Linear(d,1)
        for u in (self.quality,self.width,self.gain):
            nn.init.normal_(u.weight,std=.05/math.sqrt(d));nn.init.zeros_(u.bias)
    def decode(self,h,bw):
        h=self.norm(h)
        q=self.quality(h)*.25+.35
        b=(bw+.055*self.width(h)[:,0].tanh()).clamp(.03,.48)
        return q,b
    def forward(self,x,z0,v=None,z1=None,hidden=False,allow_preencoded=False):
        i=torch.zeros(len(z0),dtype=torch.long,device=z0.device)
        h,r=self.rfnet(self.rfnet.rf(x,allow_preencoded=allow_preencoded),self.tokens(z0,i),
                  self.tokens(z1,i+1) if z1 is not None else None,
                  self.rfnet.rf(v,allow_preencoded=allow_preencoded) if v is not None else None)
        out,b=self.decode(h,z0[:,1])
        gain=self.gain(self.norm(h))[:,0]*.125+.06
        q1,b1=(None,None) if z1 is None else self.decode(r,z0[:,1])
        d=(out[:,:K],b,gain,q1,b1)
        return (*d,self.norm(h)) if hidden else d
def util4(quality):
    return quality[:,:,0]*.2+quality[:,:,1]*.8
def loss4(result,quality,width):
    q0,b0,v,q1,b1=result
    score=util4(quality)
    delta=score.max(1).values-score[:,:K].max(1).values
    # Fit all feasible actions instead of labeling a close numerical tie
    # as a mandatory winner. Physical estimates remain the anchor for bw.
    l0=(q0-score[:,:K]).square().mean()
    l1=(q1-score).square().mean()
    gain=(v-delta).square().mean()
    bw=.5*((b0-width).abs().mean()+(b1-width).abs().mean())
    return l0+l1+.65*gain+.85*bw,torch.stack([l0,l1,gain,bw]).detach()
def decisions4(raw,candidates,price):
    q0,b0,val,q1,b1=raw
    call=val>price
    method0=q0.argmax(1)
    method1=q1.argmax(1)
    method=np.where(call,method1,method0)
    f=candidates[np.arange(len(method)),method]
    b=np.where(call,b1,b0)
    return dict(fc=f,bw=b,action=call,method=method,value=val,initial=method0,second=method1)
def raw4(h):
    return h[:,:K],h[:,K],h[:,K+1],h[:,K+2:-1],h[:,-1]
def flat4(results):
    a,b,v,c,d=results
    return torch.cat([a,b[:,None],v[:,None],c,d[:,None]],1)
