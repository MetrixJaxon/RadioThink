"""v4b: source-agnostic spectral checks. Only optional branches suppress spurs.
No hard-coded tone frequency, target-specific rate alphabet or test metadata.
"""
import numpy as np
from scipy import fft
from scipy.ndimage import uniform_filter1d, percentile_filter
from physics import as_complex,pwelch,strip,base,cat,db,calibrate,psd_summary,scalar_iq,cycle_view,time_view,iq_params,EPS
from rate_prior import shape_prior

def noise_state(z):
    p=pwelch(z)
    # Compare both halves at each frequency and a broad local neighborhood.
    # Applies only when a narrow component is stronger than BOTH baselines.
    p=uniform_filter1d(p,3,axis=1,mode='wrap')
    mirror=p[:,(-np.arange(256))%256]
    local=uniform_filter1d(p,29,axis=1,mode='wrap')
    floor=np.percentile(p,25,axis=1,keepdims=True)
    ref=np.maximum(np.maximum(1.7*mirror,.65*local),.6*floor)
    contrast=p/(ref+EPS)
    peak=contrast.argmax(1)
    freq=fft.fftfreq(256)[peak]
    mask=(contrast>1.8)
    evidence=cat(contrast.max(1),contrast.mean(1),np.sum(p*mask,1)/(p.sum(1)+EPS),np.mean(mask,1),
        abs(freq),db(p.max(1)),db(floor[:,0]),np.mean(abs(p-mirror),1),np.sum(abs(p-mirror),1)/(2*p.sum(1)+EPS))
    return contrast,evidence
def cheap(x):
    b=base(x)
    profile=shape_prior(x)
    _,artifact=noise_state(as_complex(x))
    # Replace only the 18 longest-lag summary statistics (6 lag triplets).
    b[:,-20:-2]=cat(profile,artifact)
    return b
def suppress(z):
    p,_=noise_state(z)
    # Interpolate the 256-bin contrast on the actual full FFT grid.
    n=z.shape[1]
    slots=(np.arange(n)*256/n)
    k=np.floor(slots).astype(int);frac=(slots-k)[None,:]
    ratio=p[:,k]*(1-frac)+p[:,(k+1)%256]*frac
    amp=np.sqrt(np.clip(1.25/np.maximum(ratio,EPS),.025,1.))
    u=fft.ifft(fft.fft(z,axis=1)*amp,axis=1)
    return strip(u).astype('c8')
def as_iq(z):return np.stack([z.real,z.imag],axis=-2).astype('f4')
def calibration(x,prior=None):
    z=as_complex(x)
    u=suppress(calibrate(z,prior))
    b=cheap(as_iq(u))
    return cat(b,abs(iq_params(u)))
def cycle(x,b):
    z=suppress(as_complex(x))
    # Use the cleaned spectral support to delimit the cyclic search.
    tmp=psd_summary(pwelch(z))
    return cycle_view(as_iq(z),tmp)
def more(windows):
    if windows.ndim!=4 or windows.shape[1]!=4:raise ValueError('additional observed windows required')
    u=as_complex(windows)
    # Correct one continuous sequence instead of applying four independent phase corrections.
    return time_view(as_iq(suppress(u.reshape(len(u),-1)).reshape(len(u),4,1024)))
def views(bundle):
    one=bundle[:,0]
    b=cheap(one)
    r={'base':b,'calibrate':calibration(one),'cycle':cycle(one,b)}
    if bundle.shape[1]==4:r['time']=more(bundle)
    return r

