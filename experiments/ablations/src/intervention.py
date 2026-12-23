"""Interventions for the controlled v4 adapter experiments. No changes to the archived sources."""
import os, torch
RANGES={'no_psd':(65,73),'no_cyc':(73,81),'no_spectra':(65,81),'no_time':(0,65),'no_rf':(0,81)}
FEATURES={'feat_psd','feat_cyc','feat_both'}
VALID=set(RANGES)|FEATURES|{'full','no_evidence','no_second_rf','no_second_evidence','no_initial_evidence'}
def arm():
    a=os.getenv('RT_ABL','full')
    if a not in VALID:raise ValueError(a)
    return a
def mask_rf(x):
    if arm() not in RANGES:return x
    assert x.shape[1:]==(81,2560)
    i,j=RANGES[arm()]
    y=x.clone()
    y[:,i:j]=0
    return y
def evidence(x,idx):
    a=arm()
    if a not in ('no_evidence','no_second_evidence','no_initial_evidence'):return x
    keep=torch.zeros_like(idx,dtype=torch.bool)
    if a=='no_second_evidence':keep=idx==0
    if a=='no_initial_evidence':keep=idx!=0
    # Keep flag-independent query and complete path for DDP, even with zero gradient.
    return torch.cat([x[:,:-1]*keep[:,None,None].to(x.dtype),x[:,-1:]],dim=1)
def second(x):
    return torch.zeros_like(x) if arm()=='no_second_rf' else x
def mask_features(values):
    a=arm()
    if a not in FEATURES:return values
    f,g,c,h=(x.clone() for x in values)
    assert f.shape[1:]==(5,128) and g.shape[1]==276 and c.shape[1:]==(1,512) and h.shape[1]==998
    if a in ('feat_psd','feat_both'):
        f[:,:2]=0
        g.zero_()
        h[:,768:896]=0
        h[:,-1]=0
    if a in ('feat_cyc','feat_both'):
        c.zero_()
        h[:,:768]=0
    return f,g,c,h
def attach(projector):
    if getattr(projector,'_mask_installed',False):return
    f=projector._compute_disentangled_unitary_tensors
    def masked(*args,**kwargs):return mask_features(f(*args,**kwargs))
    projector._compute_disentangled_unitary_tensors=masked
    projector._mask_installed=True
def install(RF,EV):
    raw=RF.rf
    def rf(self,iq):
        if arm() in FEATURES:
            assert self.big and iq.shape[1]!=81,'feature ablations require real IQ'
            attach(self.llm.projector)
        return mask_rf(raw(self,iq))
    RF.rf=rf
    old=EV.forward
    def tokens(self,v,a):return evidence(old(self,v,a),a)
    EV.forward=tokens
    print('Intervention',arm(),flush=True)
