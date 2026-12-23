"""Local carrier evidence and portable decision trees, no device information."""
import numpy as np
from scipy import signal,fft
from scipy.ndimage import uniform_filter1d
from functools import lru_cache
from pathlib import Path
R=Path(__file__).resolve().parents[1]
BANDS=('welch','coarse','origin','line2','line4','line8','symmetry')
TINY=1.e-12
def column(*a):
    x=np.concatenate([np.asarray(q).reshape(len(a[0]),-1) for q in a],axis=1)
    assert np.isfinite(x).all()
    return x.astype('f4')
def peaks(z,base,bw,m):
    # Recenter first to resolve the M-fold ambiguity locally.
    u=z**m
    grid=fft.fftfreq(8192)
    mask=abs(grid[None,:])<m*np.clip(.21*bw[:,None],.008,.033)
    p=abs(fft.fft(u,8192,axis=-1))**2
    idx=np.where(mask,p,0).argmax(1)
    rr=np.arange(len(z))
    pk=p[rr,idx]
    left=p[rr,(idx-1)%len(grid)];right=p[rr,(idx+1)%len(grid)]
    delta=.5*(right-left)/np.maximum(2*pk-left-right,TINY)
    freq=base+(grid[idx]+delta.clip(-.5,.5)/8192)/m
    skip=np.minimum(abs(grid-grid[idx,None]),1-abs(grid-grid[idx,None]))<.0015
    runner=np.where(mask&(~skip),p,0.).max(1)
    return freq,column(np.log1p(pk/(runner+TINY)),np.log1p(pk/(p.mean(1)+TINY)),abs(freq-base),freq-base,pk/(p.sum(1)+TINY))
def features(iq,first):
    # No evaluation targets or outputs from Qwen turn 2 can enter the carrier or query state.
    x=iq[:,0].astype(float)+1j*iq[:,1].astype(float)
    coarse=first[:,0];bw=first[:,1];ref=first[:,9]
    z=x*np.exp(-2j*np.pi*ref[:,None]*np.arange(1024))
    z-=z.mean(axis=1,keepdims=True)
    p=abs(fft.fftshift(fft.fft(z,axis=1),axes=1))**2
    ps=uniform_filter1d(p,19,axis=1,mode='wrap')
    noise=np.percentile(ps,15,axis=1)
    band=np.clip(ps-noise[:,None],0,None)
    freq=fft.fftshift(fft.fftfreq(1024))
    top=np.sort(band,axis=1)[:,-22:].mean(1)+TINY
    band=np.minimum(band/top[:,None],1.)
    # Axis of maximal mirror agreement from the self-convolution of the PSD.
    mirror=fft.irfft(fft.rfft(band,2048,axis=1)**2,n=2048,axis=1)
    ix=(np.arange(2048)-1024.)/2048.
    keep=abs(ix[None,:])<np.minimum(.025,bw[:,None]*.22)
    best=np.where(keep,mirror,-1).argmax(1)
    sym=ref+ix[best]
    vals=[ref,coarse,np.zeros_like(ref)]
    extras=[]
    for m in (2,4,8):
        cf,attr=peaks(z,ref,bw,m)
        vals.append(cf);extras.append(attr)
    vals.append(sym)
    cand=np.clip(np.stack(vals,1),-.25,.25)
    diffs=np.abs(cand[:,:,None]-cand[:,None,:])
    tx,ty=np.triu_indices(len(vals),1)
    use=(abs(freq[None,:])<=np.minimum(.45,.7*bw[:,None]))
    features=column(first[:,:8],ref,abs(ref),abs(coarse),abs(coarse-ref),np.log10((top+TINY)/(noise+TINY)),
                 band.mean(1),np.mean(band>.5,1),np.mean(band>.15,1),np.mean(band>.85,1),
                 (band*use).sum(1)/(band.sum(1)+TINY),np.std(abs(z)**2,1),np.max(abs(z),1),abs(np.mean(x,1)),
                 mirror[np.arange(len(z)),best]/(np.sum(band**2,axis=1)+TINY),np.abs(sym-ref),
                 *extras,diffs[:,tx,ty])
    return features,cand
def bw_features(a,b,x):
    return column(x,b,a[:,1]-b[:,1],abs(a[:,1]-b[:,1]),b[:,0]-a[:,9],abs(b[:,0]-a[:,9]))
@lru_cache(maxsize=120)
def hcut(cut):return signal.firwin(129,cutoff=cut,window=('kaiser',5.653),fs=1.)
def recover(x,fc,bw):
    freq=np.asarray(fc)
    z=(x[:,0].astype(float)+1j*x[:,1].astype(float))*np.exp(-2j*np.pi*freq[:,None]*np.arange(1024))
    cut=[round(float(np.clip(.62*b,.03,.45))*200)/200 for b in bw]
    h=np.stack([hcut(b) for b in cut])
    u=signal.fftconvolve(np.pad(z,((0,0),(64,64)),mode='reflect'),h,mode='valid',axes=1)
    u/=np.maximum(np.sqrt(np.mean(abs(u)**2,axis=1,keepdims=True)),TINY)
    return np.stack([u.real,u.imag],axis=1).astype('f4')
def rho(y,z,block):
    def cx(a):return a[:,0].astype(float)+1j*a[:,1].astype(float)
    a=cx(y);b=cx(z);ab=(a*b.conj()).reshape(len(a),-1,block)
    return abs(ab.sum(2)).sum(1)/np.maximum(np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1),TINY)
class PortableForest:
    """Numeric-only representation of source-trained extra trees. No pickle at runtime."""
    def __init__(self,p):
        f=np.load(p,allow_pickle=False)
        self.left,self.right,self.feature,self.cut,self.value,self.roots=[f[k] for k in ('left','right','feature','cut','value','roots')]
    def predict(self,x):
        x=np.asarray(x,dtype='f4')
        if len(x)>512:return np.concatenate([self.predict(x[i:i+512]) for i in range(0,len(x),512)])
        idx=np.tile(self.roots,(len(x),1))
        rows=np.arange(len(x))[:,None]
        for _ in range(26):
            done=self.left[idx]<0
            if done.all():break
            right=x[rows,np.maximum(self.feature[idx],0)]>self.cut[idx]
            idx=np.where(done,idx,np.where(right,self.right[idx],self.left[idx]))
        assert np.all(self.left[idx]<0)
        a=self.value[idx].mean(1)
        return a[:,0] if a.shape[1]==1 else a
def load_t4():
    folder=R/'weights/frequency'
    return {name:PortableForest(folder/(name+'.npz')) for name in ('center','accept','query')}

