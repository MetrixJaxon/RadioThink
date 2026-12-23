"""Receiver stress test. Reuses no B210 samples, labels, rates or fixed spur locations.
Separate seeds and independently drawn receiver profiles for all partitions.
"""
from simulator import cn,rrc,rms,symbols,N,L
from scipy.signal import upfirdn
import hashlib, json, sys, os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
R=Path(__file__).resolve().parents[1];S=R/'stage'
SPEC={'stress_train':(360,9831001),'stress_dev':(48,9871011),'stress_hold':(72,9932025)}
M=128
def receiver(rng,hold):
    fc=rng.choice([-1.,1.])*rng.uniform(.085,.45)
    return dict(spur_loc=fc,notch=(-fc if rng.random()<.55 else rng.uniform(-.44,.44)),
        dpth=rng.uniform(.08,.98),bw=rng.uniform(.015,.092),
        slope=rng.uniform(-.72,.72),tilt=rng.uniform(-.65,.65),phase=rng.uniform(-.004,.004),
        spur_scale=rng.uniform(-6.,13.),width=10**rng.uniform(-4.,-1.85),
        pa=rng.uniform(1.15,3.3),image=rng.uniform(-.09,.09)*np.exp(1j*rng.uniform(0,6.28)),
        dc=.085*cn(rng,1)[0],echo=rng.uniform(0.,.52))
def one(par):
    name,i=par;seed=SPEC[name][1]+i;hold=name=='stress_hold'
    rng=np.random.default_rng(seed);p=receiver(rng,hold)
    t=np.arange(N)
    freq=np.fft.fftfreq(N)
    bg=np.exp(p['slope']*np.sin(2*np.pi*freq)+p['tilt']*np.cos(2*np.pi*freq))
    bg*=1-p['dpth']*np.exp(-.5*((freq-p['notch'])/p['bw'])**2)
    if hold:bg*=.8+.25*np.cos(6*np.pi*freq+rng.uniform(-np.pi,np.pi))
    bg/=bg.mean()
    series=[]
    for j in range(M):
        r=np.exp(rng.uniform(np.log(.036),np.log(.39)))
        alpha=rng.uniform(.035,.98)
        sym=int(rng.integers(0,7))
        snr=rng.uniform(-10.,29.); cfo=rng.uniform(-.0011,.0011)
        if rng.random()<.11:cfo*=2.7
        u=(t*r+rng.random()+12.)*L
        h=rrc(alpha)
        a=upfirdn(h,symbols(rng,sym,int(u[-1]/L)+16),up=L)
        k=u.astype(int);s=a[k]*(1-u+k)+a[k+1]*(u-k)
        s+=np.roll(s,int(rng.integers(1,9)))*cn(rng,1)*p['echo']
        s/=rms(s)
        s=s/(1+(abs(s)/p['pa'])**4)**.25
        s*=np.exp(1j*(2*np.pi*cfo*t+rng.random()*6.28+np.cumsum(rng.normal(0,abs(p['phase']),N))))
        s/=rms(s)
        # Integrate receiver coloured AWGN at the injection point, excluding the independent emitter.
        noise=np.fft.ifft(np.fft.fft(cn(rng,N))*np.sqrt(bg))
        noise/=np.sqrt(bg[abs(freq-cfo)<.5*r*(1+alpha)].sum()/N*10**(snr/10))
        x=s+noise
        on=rng.random()<.85
        if on:
            # Resonant random peak, narrow tone or drifting multi-component interferer.
            center=p['spur_loc']+rng.uniform(-.007,.007)
            sigma=p['width']*rng.uniform(.5,2.)
            if rng.random()<.20:
                v=np.exp(2j*np.pi*center*t)
            elif hold and rng.random()<.55:
                v=np.exp(2j*np.pi*(center*t+.5*rng.uniform(-.025,.025)*t*t/N))
            else:
                shape=1./np.sqrt(1+((freq-center)/sigma)**2)
                v=np.fft.ifft(np.fft.fft(cn(rng,N))*shape)
            gamma=p['spur_scale']+rng.uniform(-9.,4.)
            ref=rms(noise) if rng.random()<.6 else rms(s)
            x+=v/rms(v)*np.clip(ref*10**(-gamma/20),.015,1.4)
        x=x+p['image']*x.conj()+rms(x)*p['dc']
        x=x.reshape(4,1024);amp=np.sqrt(np.mean(abs(x)**2,1));x=x/amp[:,None]
        series.append((np.stack([x.real,x.imag],1).astype('f4'),[r,snr,alpha,cfo,1.],sym,on,float(amp[0])))
    return tuple(np.asarray(v) for v in zip(*series))
def build(name):
    groups,seed=SPEC[name];n=M*groups
    with ProcessPoolExecutor(18) as ex:
        obs=list(ex.map(one,[(name,i) for i in range(groups)]))
    x,y,mod,spur,amps=map(np.concatenate,zip(*obs))
    assert np.isfinite(x).all() and x.shape==(n,4,2,1024)
    g=np.repeat(seed+np.arange(groups),M)
    np.savez(S/'meta'/(name+'.npz'),y=y.astype('f4'),group=g,sid=seed*M+np.arange(n),mod=mod,spur=spur)
    np.save(S/'iq'/(name+'.npy'),x)
    print(name,n,groups,'receiver seeds',seed,seed+groups-1,'labels',y.min(0),y.max(0))
    (R/'control/queue_b'/ (name+'.json')).write_text(json.dumps(dict(name=name,tag=name,n=n,
        views=4,dtype='float32',rms=False,stride=512)))
if __name__=='__main__':
    (R/'control/queue_b').mkdir(exist_ok=True)
    for nm in ['stress_dev','stress_train','stress_hold']:build(nm)
    print('COMMITTED')

