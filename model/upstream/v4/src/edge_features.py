"""Rate-conditioned spectral and cyclostationary evidence for T3.
All frequencies are in cycles/sample. Only 1024 observed samples are used.
No label, true rate or identity is a permitted feature. Base mode does not use cyclic views.
"""
import numpy as np
from scipy import fft
from physics import as_complex,strip,cat,EPS
from adaptive_tools import suppress
SIZE=64
def cxpower(z):return z.real*z.real+z.imag*z.imag
def smooth(z,axis=-1):
    return (.5*z+.25*(np.roll(z,1,axis)+np.roll(z,-1,axis)))
def bins(v,grid):
    # Integral of a piecewise constant spectral grid evaluated at fractional edges.
    n=v.shape[1]
    points=n*(.5+grid)
    q=np.clip(points,0.,n-1.000001)
    k=np.floor(q).astype(int)
    a=fft.fftshift(v,axes=1)
    integral=np.concatenate([np.zeros_like(a[:,:1]),np.cumsum(a,axis=1,dtype='c16' if np.iscomplexobj(v) else 'f8')],1)
    row=np.arange(len(v))[:,None]
    edge=integral[row,k]+(q-k)*a[row,k]
    return np.diff(edge,axis=1)/np.maximum(np.diff(points,axis=1),EPS)
def envs(z,rate,cfo):
    win=np.hanning(1024).astype('f4')
    win/=np.linalg.norm(win)
    spec=cxpower(fft.fft(z*win,axis=1))
    # Inspect both spectral shoulders in units of the predicted symbol rate.
    grid=np.linspace(-1.2,1.2,2*SIZE+1)[None,:]*rate[:,None]+cfo[:,None]
    p=bins(spec,grid)
    p0=np.maximum(p,1e-7)
    r=p0[:,SIZE:];l=p0[:,SIZE-1::-1]
    total=.5*(r+l)
    limit=np.percentile(total[:,:26],70,axis=1,keepdims=True)+EPS
    ps=np.stack([np.log(r),np.log(l),np.log(total),np.minimum(total/limit,6.),
        (r-l)/(r+l),np.log(np.minimum(r,l))],axis=1)
    near=np.median(total[:,51:64],axis=1)
    avg=np.mean(total[:,:15],axis=1)
    return ps,cat(np.log(limit),np.log(near),np.log(avg),np.log(np.percentile(spec,[10,50,95],axis=1).T+EPS))
def local_line(s,freq):
    j=s.argmax(axis=1);i=np.arange(len(j))
    v=np.log(np.maximum(s,1e-18));u=v[i,j]
    aa=v[i,np.maximum(j-1,0)];bb=v[i,np.minimum(j+1,v.shape[1]-1)]
    sub=np.clip(.5*(bb-aa)/np.maximum(2*u-aa-bb,1.e-6),-.5,.5)
    fine=freq[j]+sub*(freq[1]-freq[0])
    p=s[i,j]
    return fine,p
def lock_clock(z,r):
    # Search a local, continuous rate interval. No predefined alphabet.
    n=4096
    line=np.zeros((len(z),n//2+1),'f4')
    for k in (0,1,3,5):
        y=z[:,k:]*z[:,:1024-k].conj()
        y-=y.mean(axis=1,keepdims=True)
        y*=np.hanning(1024-k)[None,:].astype('f4')
        sp=cxpower(fft.fft(y,n=n,axis=1))
        line+=sp[:,:n//2+1]+sp[:,(-np.arange(n//2+1))%n]
    freq=np.arange(n//2+1)/n
    search=abs(freq[None,:]-r[:,None])<(.00175+.095*r[:,None])
    curve=line*search
    peak,pp=local_line(curve,freq)
    bg=curve.sum(1)/np.maximum(search.sum(1),1)
    conf=pp/(bg+EPS)
    return peak,cat(np.log1p(conf),np.log1p(pp),np.log1p(bg),np.log((pp+EPS)/(line.mean(1)+EPS)),peak-r,peak)
def cross(z,rate,cfo):
    n=np.arange(1024,dtype='f4')[None,:]
    win=np.hanning(1024).astype('f4');win/=np.linalg.norm(win)
    u=np.exp(-1j*np.pi*rate[:,None]*n).astype('c8')
    pos=fft.fft(z*win*u,axis=1)
    neg=fft.fft(z*win*u.conj(),axis=1)
    grid=np.linspace(-.6,.6,SIZE+1)[None,:]*rate[:,None]+cfo[:,None]
    a=np.maximum(bins(cxpower(pos),grid),EPS)
    b=np.maximum(bins(cxpower(neg),grid),EPS)
    w=bins(pos*neg.conj(),grid)
    # Align the unknown common symbol-timing phase. Do not match a known pilot.
    total=w[:,22:42].sum(1,keepdims=True)
    w*=total.conj()/(abs(total)+EPS)
    p=a+b+EPS
    coherence=2*w/p
    smooth_c=2*smooth(w)/smooth(p)
    profile=np.stack([np.log(a),np.log(b),np.log(p),coherence.real,coherence.imag,
        smooth_c.real,abs(smooth_c),(a-b)/p],axis=1)
    sc=cat(np.log(abs(total)+EPS),abs(w.sum(1))/(p.sum(1)+EPS),
        *[np.sum(w[:,32-j:32+j].real,1)/np.sum(p[:,32-j:32+j],1) for j in (3,6,12,20)])
    return profile,sc
def harmonics(z,r,alpha):
    f=fft.fftfreq(1024)
    cut=np.clip(.56*r*(1.+alpha),.025,.47)
    filt=1./np.sqrt(1.+(abs(f[None,:])/cut[:,None])**16)
    x=strip(fft.ifft(fft.fft(z,axis=1)*filt.astype('f4'),axis=1))
    phase=x/(abs(x)+1e-5)
    ans=[]
    for order in (2,4,8):
        stop=int(np.ceil(.005*4096*order));grid=np.arange(-stop,stop+1)
        for amp in (np.minimum(abs(x),2.)**2,np.minimum(abs(x),1.35)):
            u=(phase**order)*amp
            p=cxpower(fft.fft(u,n=4096,axis=1)[:,grid%4096])
            pos,peak=local_line(p,grid/(order*4096.))
            ans.extend([np.clip(pos,-.005,.005),np.log((peak+EPS)/(p.mean(1)+EPS)),
                np.log((peak+EPS)/(np.median(p,axis=1)+EPS)),np.log((peak+EPS)/1024**2)])
    return cat(*ans)
def evidence(x,pred,base,cycle):
    """Return [batch,channels,64], [batch,aux]. The two estimates are out-of-fold at fit time."""
    q=np.asarray(pred,dtype='f4')
    b=np.asarray(base,dtype='f4')
    assert q.shape==b.shape==(len(x),4) and x.shape[1:]==(2,1024)
    z=strip(as_complex(x))
    r=np.clip(q[:,0],.02,.48)
    fc=q[:,3]
    ps,meta=envs(z,r,fc)
    aux=cat(q,b,meta)
    if cycle:
        u=suppress(z)
        rate,conf=lock_clock(u,r)
        rate=np.clip(rate,.01,.49)
        sub,extra=cross(u,rate,fc)
        fixed,detail=envs(u,rate,fc)
        h=harmonics(u,rate,q[:,2])
        ps=np.concatenate([ps,fixed,sub],axis=1)
        aux=cat(aux,conf,extra,detail,h)
    assert np.isfinite(ps).all() and np.isfinite(aux).all()
    return ps.astype('f4'),aux.astype('f4')

