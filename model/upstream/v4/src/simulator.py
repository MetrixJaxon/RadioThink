"""RF-v4 simulator. Source-only calibration and receiver-disjoint test episodes.
Native continuous samples/symbol, RRC from its analytical pulse. No target lookup table.
"""
from pathlib import Path
import numpy as np, math, os, hashlib, json, sys
import scipy.signal as sig
from concurrent.futures import ProcessPoolExecutor
R=Path(__file__).resolve().parents[1]
N=4096
GR=128
L=16
DIMS={'sim_train':768,'sim_dev':64,'sim_hold':96}
SEEDS={'sim_train':7328100,'sim_dev':7485000,'sim_hold':8102000}
def rrc(alpha):
    t=np.arange(-8*L,8*L+1,dtype=float)/L
    a=float(alpha)
    with np.errstate(divide='ignore',invalid='ignore'):
        x=(np.sin(np.pi*t*(1-a))+4*a*t*np.cos(np.pi*t*(1+a)))/(np.pi*t*(1-(4*a*t)**2))
    x[t==0]=1+a*(4/np.pi-1)
    point=np.abs(np.abs(4*a*t)-1)<1.e-7
    x[point]=(a/np.sqrt(2))*((1+2/np.pi)*np.sin(np.pi/(4*a))+(1-2/np.pi)*np.cos(np.pi/(4*a)))
    return x
def cn(rng,n):
    return (rng.standard_normal(n)+1j*rng.standard_normal(n))*(.5**.5)
def rms(z):return np.sqrt(np.mean(np.abs(z)**2))
def symbols(rng,k,n):
    if k<4:
        m=[2,4,8,16][k]
        return np.exp(2j*np.pi*(rng.integers(m,size=n)+.5)/m)
    m=[4,8,16][k-4]
    return ((2*rng.integers(m,size=n)-(m-1))+1j*(2*rng.integers(m,size=n)-(m-1)))/math.sqrt(2*(m*m-1)/3)
def profile(seed,shift=False):
    rg=np.random.default_rng(seed)
    ideal=rg.random()<.14 and not shift
    scale=0. if ideal else (1.4 if shift else 1.)
    return dict(gain=rg.uniform(-.065,.065)*scale,iq_rad=rg.uniform(-.08,.08)*scale,
      dc_re=rg.uniform(-.08,.08)*scale,dc_im=rg.uniform(-.08,.08)*scale,
      sigma=rg.uniform(.0,.003)*scale,pa=rg.uniform(1.25,3.5) if not ideal else 20.,
      color=rg.uniform(-.12,.12)*scale, multipath=rg.uniform(.0,.5)*scale,
      droop=rg.random()<.6 and shift)
def simulate(rng,p,shift):
    # Received normalized frequency already includes the sampling clock factor.
    sr=math.exp(rng.uniform(math.log(.035),math.log(.39)))
    alpha=rng.uniform(.035,.98)
    snr=rng.uniform(-10.,29.)
    cfo=rng.uniform(-.001,.001) if rng.random()<.92 else rng.uniform(-.003,.003)
    k=int(rng.integers(0,7))
    times=(np.arange(N)*sr+12.+rng.random())*L
    n=int(np.ceil(times[-1]/L))+15
    signal=sig.upfirdn(rrc(alpha),symbols(rng,k,n),up=L)
    index=times.astype(np.int32)
    z=signal[index]*(1-(times-index))+signal[index+1]*(times-index)
    if p['multipath']>0:
        z=z+np.roll(z,int(rng.integers(1,9)))*p['multipath']*cn(rng,1)
    z=z/rms(z)
    z=z/(1.+(np.abs(z)/p['pa'])**4)**.25
    z*=np.exp(1j*(rng.uniform(-np.pi,np.pi)+2*np.pi*cfo*np.arange(N)+np.cumsum(rng.standard_normal(N)*p['sigma'])))
    if p['droop']:z=z-.23*np.roll(z,2)
    z/=rms(z)
    # Label definition: signal power divided by AWGN power integrated over
    # the two-sided theoretical occupied RRC bandwidth at the noise injection point.
    bw=sr*(1.+alpha)
    w=cn(rng,N)
    w=w+p['color']*np.roll(w,1)
    # Exact expectation of the two-tap noise spectrum integrated in [-bw/2,bw/2].
    integral=bw*(1+p['color']**2+2*p['color']*np.sinc(bw)*np.cos(2*np.pi*cfo))
    z=z+w/np.sqrt(integral*10**(snr/10))
    u,q=z.real,z.imag
    z=(1+p['gain'])*u+1j*(1-p['gain'])*(math.cos(p['iq_rad'])*q+math.sin(p['iq_rad'])*u)
    z+=complex(p['dc_re'],p['dc_im'])*rms(z)
    z=z.reshape(4,1024)
    raw=np.sqrt(np.mean(np.abs(z)**2,axis=1))
    z=z/raw[:,None]
    return np.stack((z.real,z.imag),axis=1).astype('f4'),raw[0],[sr,snr,alpha,cfo,1.],k
def episode(arg):
    split,g=arg
    seed=SEEDS[split]+g
    p=profile(seed,split=='sim_hold')
    rng=np.random.default_rng(np.random.SeedSequence([seed,20261217]))
    x,amp,y,m=zip(*(simulate(rng,p,split=='sim_hold') for _ in range(GR)))
    return np.stack(x),np.array(amp),np.asarray(y),np.array(m),p
def main(split,workers):
    d=R/'stage'
    ng=DIMS[split];n=ng*GR
    out=d/(split+'.npz')
    assert not out.exists()
    x=np.empty((n,4,2,1024),'f4');y=np.empty((n,5),'f4');rms1=np.empty(n,'f4'); mod=np.empty(n,'i2')
    meta=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for g,(xt,amp,yt,m,p) in enumerate(pool.map(episode,[(split,i) for i in range(ng)])):
            loc=slice(g*GR,(g+1)*GR)
            x[loc]=xt;rms1[loc]=amp;y[loc]=yt;mod[loc]=m;meta.append(p)
            if g%64==0:print('simulation',split,g,ng,flush=True)
    assert np.isfinite(x).all() and np.isfinite(y).all()
    (R/'artifacts'/(split+'_devices.json')).write_text(json.dumps(meta))
    g=np.repeat(np.arange(ng)+SEEDS[split],GR)
    with out.with_suffix('.tmp').open('wb') as f:
        np.savez(f,iq=x,rms=rms1,y=y,group=g,sid=np.arange(n)+GR*SEEDS[split],mod=mod)
    out.with_suffix('.tmp').replace(out)
    print('COMMITTED',split,n,'ranges',y.min(axis=0),y.max(axis=0))
if __name__=='__main__':
    for name in sys.argv[1:]:main(name,int(os.environ.get('SIM_CPUS',12)))
