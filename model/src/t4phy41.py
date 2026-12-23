"""IQ-only two-view evidence for T4. Completely independent of the supervised
target, v3 generated text and receiver metadata. Frequency in cycles per sample.
The optional view uses the first-view estimated center and bandwidth only.
"""
import numpy as np
from scipy import fft
from scipy.ndimage import uniform_filter1d,median_filter
from frequency import recover,rho
from edge_features import lock_clock
from serve import normalize
EPS=1.e-10
FIRST=['shape','mirror','centroid','zero','raw2','raw4','raw8']
EXTRA=['soft2','soft4','soft8','soft16','matched2','matched4','matched8','matched16','cyclic_mid']
ALL=FIRST+EXTRA
K=len(FIRST);J=len(ALL)
WIDTH4=448
def cat(*args):
    out=np.concatenate([arg.reshape(len(arg),-1) for arg in args],1).astype('f4')
    assert np.isfinite(out).all()
    return out
def row(x):return np.arange(len(x))
def iq(z):return np.stack([z.real,z.imag],1).astype('f4')
def cx(x):return x[:,0].astype('f8')+1j*x[:,1].astype('f8')
def spectrum(x):
    z=cx(x);z-=z.mean(1,keepdims=True)
    w=np.hanning(256);w/=np.linalg.norm(w)
    ps=np.mean([abs(fft.fft(z[:,i:i+256]*w,512,axis=1))**2 for i in range(0,769,128)],0)
    v=fft.fftshift(ps,axes=1)
    bg=np.percentile(v,22,axis=1,keepdims=True)
    # Robustify against a narrow spur independent of its frequency.
    med=median_filter(v,size=(1,13),mode='wrap')
    s=np.maximum(np.minimum(v,1.9*med+.38*bg)-1.18*bg,0.)
    s=uniform_filter1d(s,5,axis=1,mode='wrap')
    top=np.mean(np.sort(s,1)[:,-10:],1,keepdims=True)
    t=np.clip(s/(top+EPS),0.,1.05)
    return t,cat(np.log(top+EPS),np.log(bg+EPS),np.log((top+EPS)/(bg+EPS)),np.max(v,1)/(top[:,0]+EPS),np.std(abs(z)**2,1),np.max(abs(z),1))
def fit_band(t):
    # Coarse center and equivalent width maximize a normalized box response.
    n=len(t);g=np.arange(512)/512-.5
    assert np.isfinite(t).all() and t.min()>=0.
    w=t**.62
    cs=np.pad(np.cumsum(w,axis=1),((0,0),(1,0)))
    ks=np.arange(125,388)
    scores=[];idx=[];rads=np.arange(6,104,2)
    for h in rads:
        u=(cs[:,ks+h+1]-cs[:,ks-h])/np.sqrt(2*h+1.)
        best=u.argmax(1);scores.append(u[row(t),best]);idx.append(ks[best])
    sc=np.stack(scores,1);j=sc.argmax(1)
    f0=g[np.stack(idx,1)[row(t),j]];r0=(2*rads[j]+1)/512.
    # Profile correlation with raised cosine envelopes. The normalized shape
    # is fit on this record. Rates and centers are free, not from a label grid.
    f=f0;r=r0;al=np.full(n,.45)
    freq=np.arange(-56,57)/112
    for it in range(3):
        oldf=f.copy();oldr=r.copy();olda=al.copy()
        freq_i=f[:,None]+freq[None,:]*np.minimum(r[:,None]*2.8,.9)
        pw=freq_i*512+256;lo=pw.astype(int).clip(0,510)
        spec=t[row(t)[:,None],lo]+(pw-lo).clip(0,1)*(t[row(t)[:,None],lo+1]-t[row(t)[:,None],lo])
        spec=np.maximum(spec,0)**.58
        spec/=np.linalg.norm(spec,axis=1,keepdims=True)+EPS
        peak=np.full(n,-1.)
        for df in ([-.12,-.06,0.,.06,.12] if it==0 else np.arange(-2,3)*(.018 if it==1 else .005)):
            ff=oldf+df*oldr
            for dr in ([-.26,-.13,0.,.13,.26] if it==0 else np.arange(-2,3)*(.045 if it==1 else .013)):
                rr=(oldr*(1+dr)).clip(.02,.48)
                d=2*abs(freq_i-ff[:,None])/rr[:,None]-1.
                # Fold three candidate transitions in one vectorized pass.
                a1=np.clip(olda[:,None]+np.arange(-1,2)*[.36,.17,.075][it],.035,.99)
                u=(d[:,None,:]/a1[:,:,None]).clip(-1.,1.)
                env=(.5+.5*np.cos((u+1)*np.pi/2))**.58
                match=np.sum(env*spec[:,None,:],2)/np.maximum(np.linalg.norm(env,axis=2),EPS)
                ix=match.argmax(1);a=a1[row(t),ix];s=match[row(t),ix]
                take=s>peak
                f=np.where(take,ff,f);r=np.where(take,rr,r);al=np.where(take,a,al)
                peak=np.maximum(peak,s)
    f=f.clip(-.25,.25)
    width=(r*(1.+al)).clip(.03,.48)
    use=abs(g[None,:]-f[:,None])<.56*width[:,None]
    mass=(t*use).sum(1)
    center=np.sum(g[None,:]*t*use,1)/(mass+EPS)
    m=fft.irfft(fft.rfft(t*use,1024,axis=1)**2,n=1024,axis=1)
    ff=np.arange(1024)/1024-.5
    ix=np.where(abs(ff[None,:]-f[:,None])<.12*width[:,None],m,-1).argmax(1)
    sym=ff[ix]
    comp=cat(f0,r0,f,r,al,width,peak,sym,center,mass/(t.sum(1)+EPS),m[row(t),ix]/np.maximum((t*t*use).sum(1),EPS),abs(f),abs(sym),f-center,f-sym)
    return f,r,al,width,sym,center,comp
def line(z,m,band,weight=None):
    # Resolve the local m-fold ambiguity around the observation's own center.
    v=z**m if weight is None else (z/(abs(z)+1.e-9))**m*weight
    N=8192
    t=np.arange(N);g=fft.fftfreq(N)
    p=abs(fft.fft(v,n=N,axis=1))**2
    use=abs(g[None,:])<np.minimum(.48,(m*np.clip(.16*band,.009,.042))[:,None])
    j=np.where(use,p,0).argmax(1);i=row(z);pk=p[i,j]
    d=.5*(p[i,(j+1)%N]-p[i,(j-1)%N])/np.maximum(2*pk-p[i,(j-1)%N]-p[i,(j+1)%N],EPS)
    val=(g[j]+d.clip(-.5,.5)/N)/m
    diff=abs(t[None,:]-j[:,None]);keep=use&(diff>12)&(diff<N-12)
    runner=np.where(keep,p,0).max(1)
    bg=(p*keep).sum(1)/keep.sum(1).clip(1)
    c=cat(val,abs(val),np.log((pk+EPS)/(runner+EPS)),np.log((pk+EPS)/(bg+EPS)),np.log((pk+EPS)/(p.mean(1)+EPS)),pk/(p.sum(1)+EPS))
    return val,c
def summary(cand,f,rate,bw):
    d=(cand-f[:,None])/bw[:,None]
    dist=abs(cand[:,:,None]-cand[:,None,:])
    # Consensus at one-window resolution and coarse disagreement.
    close=(np.exp(-np.minimum((dist*1400.)**2,100.))).sum(2)
    other=np.partition(dist,1,axis=2)[:,:,1]
    return cat(cand,d,np.abs(cand)*128.,close,np.log(other+1.e-6),rate,bw)
def compress(x):
    assert x.shape[1]<=WIDTH4,x.shape
    return np.pad(x,((0,0),(0,WIDTH4-x.shape[1])))
def initial(x):
    # Input is amplitude-normalized, not receiver calibrated.
    t,noise=spectrum(x)
    f,r,al,bw,sym,center,meta=fit_band(t)
    z=cx(x)*np.exp(-2j*np.pi*f[:,None]*np.arange(1024))
    raw=[f,sym,center,np.zeros_like(f)];ext=[]
    for m in (2,4,8):
        v,c=line(z,m,bw);raw.append(f+v);ext.append(c)
    cand=np.stack(raw,1).clip(-.25,.25)
    state=cat(f,bw,r,al,noise,meta,summary(cand,f,r,bw),*ext,t.reshape(len(t),64,8).mean(2))
    return compress(state),cand.astype('f4')
def cyclic_mid(z,rate,alpha):
    n=np.arange(1024)[None,:]
    pro=np.exp(-1j*np.pi*rate[:,None]*n)
    p=fft.fft(z*pro,axis=1);q=fft.fft(z*pro.conj(),axis=1)
    s=p*q.conj()
    g=fft.fftfreq(1024)[None,:]
    valid=abs(g)<np.clip(rate[:,None]*(alpha[:,None]*.65+.12),.012,.22)
    w=s*valid
    ph=w.sum(1)
    align=(w*ph.conj()[:,None]/(abs(ph)[:,None]+EPS)).real
    c=(align*g).sum(1)/np.maximum(abs(ph),EPS)
    coarse=c.clip(-.02,.02)
    return coarse,cat(coarse,abs(ph)/(abs(w).sum(1)+EPS),abs(ph)/(abs(p)**2+abs(q)**2).sum(1))
def revisit(x,z0,c0):
    # Shift & filter *only* using the initial view. More RF tokens use this view.
    f,bw,r,al=z0[:,:4].astype('f8').T
    z=recover(x,f,bw)
    u=cx(z)
    locked,stats=lock_clock(u,r)
    r1=np.where((stats[:,0]>2.)&(abs(locked-r)<.11*r),locked,r)
    off,quality=cyclic_mid(u,r1,al)
    g=abs(fft.fftfreq(1024))[None,:]
    rc=np.sqrt(.5+.5*np.cos(np.pi*.5*(np.clip((2*g/r1[:,None]-1.)/al[:,None],-1.,1.)+1.)))
    m=fft.ifft(fft.fft(u,axis=1)*rc,axis=1)
    m/=np.maximum(np.sqrt(np.mean(abs(m)**2,1,keepdims=True)),EPS)
    n=np.arange(1024)[None,:]
    theta=2*np.pi*r1[:,None]*n
    clock=(abs(m)**2*np.exp(-1j*theta)).sum(1)
    taper=(.55+.45*np.cos(theta+np.angle(clock)[:,None]))**3
    ext=[];extra=[]
    for x1,amp in [(u,np.minimum(abs(u),1.35)**2),(m,taper*np.minimum(abs(m),1.5)**3)]:
        for order in [2,4,8,16]:
            v,c=line(x1,order,bw,amp)
            ext.append(c);extra.append(f+v)
    extra.append(f+off)
    cand=cat(c0,*extra).clip(-.25,.25)
    state=cat(f,bw,r,al,stats,quality,r1,abs(clock)/1024.,summary(cand,f,r1,bw),*ext)
    return z,compress(state),cand
def build4(x):
    x=normalize(x)
    u,c=initial(x);iq2,v,all_c=revisit(x,u,c)
    assert np.array_equal(c,all_c[:,:K])
    return dict(iq=x,z0=u,z1=v,iq2=iq2,cand=all_c)
def score_candidates(d,ref):
    # No reference is available until scoring. All candidates use identical bandwidth.
    a=[]
    for j in range(J):
        rec=recover(d['iq'],d['cand'][:,j],d['z0'][:,1])
        a.append(np.stack([rho(ref,rec,64),rho(ref,rec,1024)],1))
    return np.stack(a,1).astype('f4')
