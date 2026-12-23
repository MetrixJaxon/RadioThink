"""Signal evidence tools, independent of labels, prompts, device name and file source.
All frequencies are cycles/sample. All axes refer to complex IQ at the effective rate.
"""
import numpy as np
from scipy import fft
from scipy.ndimage import uniform_filter1d
EPS=1e-10
ACTIONS=('stop','cycle','calibrate','time')
RANGES=np.array([[0.,.5],[-20.,35.],[0.,1.],[-.005,.005]],dtype='f4')
def as_complex(x):
    return (x[...,0,:].astype('f4')+1j*x[...,1,:].astype('f4')).astype('c8')
def strip(x):
    x=x-x.mean(axis=-1,keepdims=True)
    return x/np.sqrt(np.mean(abs(x)**2,axis=-1,keepdims=True)+EPS)
def db(x):return 10*np.log10(np.maximum(x,1.e-10))
def cat(*items):
    n=len(items[0]);out=np.concatenate([np.asarray(v).reshape(n,-1) for v in items],1).astype('f4')
    assert np.isfinite(out).all()
    return out
def pwelch(z):
    # Frequency order starts at zero; all signal spectra use unit input power.
    zz=np.lib.stride_tricks.sliding_window_view(z,256,axis=1)[:,::128,:]
    win=np.hanning(256).astype('f4')
    return np.mean(abs(fft.fft(zz*win,axis=-1))**2,axis=1)/(win@win)
def scalar_iq(z):
    a=abs(z);pw=a*a
    second=(z*z).mean(1)
    c4=(z**4).mean(1)
    lag=[]
    for k in [1,2,3,4,6,8,12,16,24,32,48,64]:
        r=(z[:,k:]*z[:,:-k].conj()).mean(1)
        lag.extend([r.real,r.imag,abs(r)])
    return cat(pw.var(1),np.mean(pw**3,1),np.percentile(pw,[1,10,50,90,99],axis=1).T,
               second.real,second.imag,abs(second),c4.real,c4.imag,abs(c4),*lag)
def psd_summary(psd):
    f=np.fft.fftfreq(256).astype('f4')
    sm=uniform_filter1d(psd,7,axis=-1,mode='wrap')
    nf=np.percentile(sm,20,axis=1).astype('f4')+EPS
    s=np.maximum(sm-nf[:,None],0)
    top=np.sort(s,axis=1)[:,-8:].mean(axis=1)+EPS
    rr=np.clip(s.mean(1)/top,.004,.5)
    pos=s/top[:,None]
    widths=np.stack([(pos>p).mean(1) for p in [.95,.8,.65,.5,.35,.25,.15,.05]],1)
    alpha=np.clip((widths[:,6]-widths[:,1])/(rr*1.05+EPS),0,1)
    energy=np.maximum(psd.mean(1)-nf,EPS)
    snr=np.clip(db(energy/(nf*rr*(1+alpha)+EPS)),-20,35)
    fc=np.clip(np.sum(s*f[None,:],1)/np.maximum(s.sum(1),EPS),-.005,.005)
    pct=np.percentile(psd,[1,5,10,15,20,30,45,65,85,95,99],axis=1).T
    extra=[]
    for off in [.03,.06,.10,.15,.20,.25,.30,.35,.40,.45]:
        extra.extend([db(psd[:,abs(f)<off].mean(1)),db(psd[:,abs(f)>off].mean(1))])
    # Retain both sides for images, adjacent-channel energy and asymmetry.
    profile=db(psd.reshape(len(psd),128,2).mean(-1))
    return cat(rr,snr,alpha,fc,db(nf),db(top),db(energy),widths,db(pct),profile,*extra)
def welch_baseline(z):
    """Reference Welch + cyclic estimator, matching the original external DSP summary."""
    u=z.reshape(len(z),-1)
    v=np.lib.stride_tricks.sliding_window_view(u,256,axis=1)[:,::128,:]
    v=v-v.mean(-1,keepdims=True)
    win=np.hanning(257)[:-1].astype(float)
    p=fft.fftshift(np.mean(abs(fft.fft(v*win,axis=-1))**2,axis=1)/(win@win),axes=1)
    f=fft.fftshift(fft.fftfreq(256));freq=fft.rfftfreq(u.shape[1])
    sel=(freq>=.02)&(freq<=.48)
    cyc=abs(fft.rfft(abs(z)**2,axis=1))[:,sel]
    peak=cyc.max(1)>3.5*np.median(cyc,axis=1)
    sp=uniform_filter1d(p,5,axis=1,mode='constant')
    nf=np.percentile(sp,15,axis=1);height=np.maximum(sp.max(1)-nf,EPS)
    width=lambda t:np.mean(sp>=nf[:,None]+t*height[:,None],1)
    rs=np.where(peak,freq[sel][cyc.argmax(1)],width(.25))
    mask=abs(f)[None,:]<=np.maximum(.45*rs[:,None],.05)
    pm=(mask*p).sum(1)/mask.sum(1)
    o=np.percentile(p,20,axis=1)
    snr=np.clip(db(np.maximum((pm-o)/np.maximum(o,EPS),.001)),-20,35)
    return cat(rs,snr)
def base(x):
    z=as_complex(x)
    return cat(psd_summary(pwelch(z)),scalar_iq(z),z.mean(1).real,z.mean(1).imag)
def iq_params(z):
    m=z.mean(1);c=z-m[:,None]
    k=(c*c).mean(1)/(np.mean(abs(c)**2,axis=1)+EPS)
    return np.stack((m,k),axis=1)
def calibrate(z,hist=None):
    # Widely-linear inverse is valid for proper signals. Back off when the
    # observed impropriety could be inherent (BPSK) or too large.
    x=iq_params(z) if hist is None else hist
    k=x[:,1].copy()
    k[abs(k)>.3]=0
    coef=k/(1+np.sqrt(np.maximum(1-abs(k)**2,0)))
    y=z-x[:,0,None]
    return strip(y-coef[:,None]*y.conj())
def online_priors(z,warm=8):
    # One contiguous session per call. No cross-session state. State before
    # the current record contains only moments from previous unlabelled inputs.
    pars=iq_params(z)
    prev=np.zeros_like(pars);state=np.zeros(2,'c8');count=0
    for i,r in enumerate(pars):
        prev[i]=state if count>=warm else r
        if abs(r[1])<.30 and abs(r[0])<.22:
            count+=1
            state+=(r-state)/min(count,32)
    return prev
def cal_view(x,hist=None):
    z=as_complex(x);u=calibrate(z,hist);p=pwelch(u)
    f=np.fft.fftfreq(256)
    # A smooth floor slope estimate on spectral edges.
    n0=np.median(p[:,np.abs(f)>.42],axis=1)
    n1=np.median(p[:,(np.abs(f)>.31)&(np.abs(f)<.40)],axis=1)
    # Limit the change; coloured noise or occupied edges can bias this fit.
    shape=np.clip(n1/(n0+EPS)-1,-.35,.35)
    shape=(1+shape[:,None]*(np.cos(2*np.pi*f)[None,:]+1))
    pp=p/np.maximum(shape,.45)
    return cat(psd_summary(pp),scalar_iq(u),db(n0),db(n1),np.abs(iq_params(u)))
def _peak(q,f,mask):
    # q is a positive power spectrum on frequencies f. Suppress close neighbours.
    rows=np.arange(len(q))
    inside=np.where(mask,q,0)
    peak=inside.argmax(1)
    best=inside[rows,peak]
    runner=np.where(abs(peak[:,None]-np.arange(len(f)))>2,inside,0).max(1)
    left=inside[rows,np.maximum(peak-1,0)];right=inside[rows,np.minimum(peak+1,len(f)-1)]
    delta=np.clip(.5*(right-left)/np.maximum(2*best-left-right,1.e-10),-.5,.5)
    val=f[peak]+delta*(f[1]-f[0])
    ratio=np.minimum(best/(runner+EPS),100)
    return cat(val,ratio,db(best),db(runner),np.sum(mask,axis=-1)+np.zeros(len(q)),peak)
def _power_cfo(z):
    # Strong second/fourth power lines are meaningful for some constellations.
    n=z.shape[1];f=fft.fftfreq(2*n)
    out=[]
    for m in [2,4,8]:
        sel=np.abs(f)<=.005*m
        u=z**m
        q=abs(fft.fft(u,n=2*n,axis=1)[:,sel])**2
        g=f[sel]/m
        peak=g[q.argmax(1)]
        out.extend([peak,db(q.max(1)/(q.mean(1)+EPS)),db(q.max(1)/(np.median(q,axis=1)+EPS))])
    return cat(*out)
def cyclic(z,coarse):
    z=strip(z)
    n=z.shape[1];freq=np.arange(4,n//2+1)/n
    q=np.zeros((len(z),len(freq)),dtype=np.float32)
    for lag in range(9):
        v=z[:,lag:]*z[:,:n-lag].conj()
        v-=v.mean(axis=1,keepdims=True)
        s=fft.fft(v,n=n,axis=1)/v.shape[1]
        q+=.5*(abs(s[:,4:n//2+1])**2+abs(s[:,-4:-(n//2)-1:-1])**2)
        if lag==0:
            a=_peak(q,freq,np.ones((1,len(freq)),bool))
            q0=q.copy()
    rr=coarse[:,0:1]
    valid=(freq>=.5*rr)&(freq<=2*rr)
    b=_peak(q,freq,valid)
    index=freq[b[:,-1].astype(int)]
    chosen=np.where((b[:,1]>2)&(b[:,4]>6),index,rr[:,0])
    strong=np.where((abs(a[:,0]-rr[:,0])<=.25*rr[:,0])&(a[:,1]>=1.26394116),a[:,0],rr[:,0])
    checked=np.where(abs(a[:,0]-rr[:,0])>.25*rr[:,0],chosen,strong)
    # Local background normalization discounts a broad lobe from the finite data window.
    avg=uniform_filter1d(q,31,axis=1,mode='nearest')
    merit=q/(np.maximum(avg-q/31,0)+1.e-10)
    f0=_peak(merit,freq,valid);b0=_peak(q0,freq,valid)
    s=_peak(q,freq,np.ones((1,len(freq)),bool))
    # A normalized row of matched cyclic evidence, available only after invoking this action.
    ids=np.rint((np.linspace(.5,1.5,49)*rr)*n).astype(int)-4
    raw=np.take_along_axis(merit,np.clip(ids,0,len(freq)-1),axis=1)
    return cat(checked,chosen,rr,b,f0,a,b0,s,_power_cfo(z),np.minimum(raw,100))
def cycle_view(x,coarse):return cyclic(as_complex(x),coarse)
def time_view(windows):
    if windows.ndim!=4 or windows.shape[1]!=4:raise ValueError('three additional, consecutive measured windows are required')
    z=as_complex(windows)
    u=z.reshape(len(z),-1)
    pp=psd_summary(pwelch(u))
    c=cyclic(u,pp)
    each=psd_summary(pwelch(z.reshape(len(z)*4,-1)))[:,:4].reshape(len(z),4,4)
    return cat(c,pp,each.mean(1),each.std(1))
def all_views(x,advance=True):
    one=x[:,0]
    cheap=base(one)
    rec={'base':cheap,'calibrate':cal_view(one),'cycle':cycle_view(one,cheap),
         'old_dsp':welch_baseline(as_complex(one))}
    if advance and x.shape[1]==4:rec['time']=time_view(x)
    return rec

