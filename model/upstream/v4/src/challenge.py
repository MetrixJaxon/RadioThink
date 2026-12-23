"""Sealed, post-training stress test. Separate analytical pulse evaluator, disjoint seeds.
Do not use these records in training, thresholding or checkpoint selection.
"""
from pathlib import Path
import numpy as np
import json,hashlib,os,time,sys
from concurrent.futures import ProcessPoolExecutor
R=Path(__file__).resolve().parents[1]
C=R/'challenge'
D=C/'stage'
N=64;GROUPS=64;SEED=190017311
def sha(file):return hashlib.sha256(file.read_bytes()).hexdigest()
def check():
    spec=json.loads((C/'protocol.json').read_text())
    for k,h in spec['files'].items():assert sha(R/k)==h,k
    return spec
def commit():
    C.mkdir(exist_ok=True)
    D.mkdir(exist_ok=True)
    for name in ('artifacts','results'):(C/name).mkdir(exist_ok=True)
    tracked={}
    src=('parameters_live','frequency_live','policy','reader','data','score','adaptive_tools','v3_bridge',
         't4_qwen','carrier_guard','frequency','rate_prior','physics','serve','challenge','challenge_model','challenge_score')
    for name in src:
        f=R/'src'/(name+'.py');tracked[str(f.relative_to(R))]=sha(f)
    for file in (R/'weights/frequency').glob('*'):
        if file.is_file():tracked[str(file.relative_to(R))]=sha(file)
    for folder in (R/'guarded/config',R/'config'):
        d=json.loads((folder/'frozen_manifest.json').read_text())
        for k,h in d['files'].items():
            assert sha(R/k)==h,k
            tracked[k]=h
    spec=dict(aim='Post-training synthetic validation only. No checkpoint selection from this evaluation.',
        time=time.time(),files=tracked,devices=GROUPS,bursts_per_device=N,seed=SEED,
        priors='Fractional-time pulse synthesis, RRC and RC, continuous alpha and symbol rate. Independent T3 and T4 seeds. 4 receiver regimes, 16 devices per regime.',
        metrics='Primary T3 symbol-rate MAE on single windows. Secondary measured stream availability, SNR, alpha and CFO. Primary T4 local 64 and global 1024 coherence reported together. Also normalized fc error.',
        budget='Frozen dev 50 threshold. Compare v3 neutral, no extra tool, same-count randomized and adaptive. Report all groups including failures.',
        limitations='Synthetic receiver conditions only. A single simulated receiver is one cluster for paired resampling. No inference about geographic/device population.')
    with (C/'protocol.json').open('x') as h:json.dump(spec,h,indent=2)
    print('locked',len(tracked))
def norm(z):return z/np.sqrt(np.mean(abs(z)**2))
def white(r,n):return (r.normal(size=n)+1j*r.normal(size=n))/np.sqrt(2.)
def pulse(u,a,matched):
    # Direct evaluation in symbol time. sinc uses sin(pi u)/(pi u).
    if matched:
        t=2*a*u
        with np.errstate(invalid='ignore',divide='ignore'):
            p=np.sinc(u)*np.cos(np.pi*a*u)/(1-t*t)
        return np.where(abs(abs(t)-1)<1e-6,np.pi*.25*np.sinc(.5/a),p)
    t=4*a*u
    with np.errstate(invalid='ignore',divide='ignore'):
        p=((1-a)*np.sinc((1-a)*u)+4*a/np.pi*np.cos(np.pi*(1+a)*u))/(1-t*t)
    singular=a/np.sqrt(2.)*((1+2/np.pi)*np.sin(np.pi/(4*a))+(1-2/np.pi)*np.cos(np.pi/(4*a)))
    return np.where(abs(abs(t)-1)<1e-6,singular,p)
def constellation(r,k,n):
    if k<2:return np.exp(2j*np.pi*r.integers(0,4*2**k,n)/(4*2**k))
    if k==4:
        j=r.integers(0,16,n)
        return np.where(j<4,np.exp(2j*np.pi*(j+.5)/4),2.75*np.exp(2j*np.pi*(j-4)/12))
    m=4 if k==2 else 8
    return (2*r.integers(0,m,n)-m+1)+1j*(2*r.integers(0,m,n)-m+1)
def frame(arg):
    device,task=arg
    r=np.random.default_rng(np.random.SeedSequence([SEED+device,task]))
    regime=device//16
    n=4096 if task==3 else 1024
    t=np.arange(n);f=np.fft.fftfreq(n)
    im=r.uniform(.01,.08)*np.exp(2j*np.pi*r.random())
    dc=r.uniform(0,.04)*np.exp(2j*np.pi*r.random())
    tau=r.uniform(.45,4.8)
    h=r.uniform(.15,.55)*np.exp(2j*np.pi*r.random())
    resp=1+h*np.exp(-2j*np.pi*f*tau)
    ripple=np.exp(.20*np.cos(2*np.pi*f*r.uniform(.8,2.4)+r.random()*6.28))
    out=[];labels=[];refs=[];details=[]
    for _ in range(N):
        rate=r.uniform(.065,.231);alpha=r.uniform(.06,.87);energy=rate*(1+alpha)
        snr=r.uniform(-6.,26.)
        if task==3:fc=r.uniform(-.00135,.00135)
        else:fc=0. if r.random()<.2 else r.uniform(-.222,.222)
        k=int(r.integers(0,5))
        grid=(t*rate+r.random()+14)
        idx=grid.astype(int)[:,None]+np.arange(-10,11)[None,:]
        symbols=constellation(r,k,int(grid[-1])+15)
        v=(symbols[idx]*pulse(grid[:,None]-idx,alpha,regime==3)).sum(1)
        s=norm(v)
        # Target is the clean time-aligned pre-channel waveform at baseband.
        desired=norm(np.fft.ifft(np.fft.fft(s)*resp)) if regime in (1,3) else s
        jitter=np.cumsum(r.normal(size=n))*r.uniform(.0005,.0045)
        mixed=desired*np.exp(1j*(jitter+2*np.pi*fc*t+r.random()*2*np.pi))
        temp=white(r,n)
        ps=ripple if regime in (1,2,3) else np.ones(n)
        noise=np.fft.ifft(np.fft.fft(temp)*ps)
        measured=np.mean(ps**2*(abs(f-fc)<=.5*energy))
        noise/=np.sqrt(measured*10**(snr/10))
        x=mixed+noise
        if regime==2:
            center=r.choice([-1,1])*r.uniform(.09,.43)
            x+=np.exp(2j*np.pi*(center*t+.5*r.uniform(-.16,.16)*t*t/n))*r.uniform(.1,.75)
        if regime==3:
            x+=white(r,n)*r.uniform(1.,4.)*(r.random(n)<.012)
        x=x+np.conj(x)*im+dc*np.sqrt(np.mean(abs(x)**2))
        u=x.reshape(-1,1024);u=u/np.sqrt(np.mean(abs(u)**2,axis=1,keepdims=True))
        out.append(np.stack((u.real,u.imag),axis=1))
        if task==3:labels.append([rate,snr,alpha,fc,1])
        else:
            labels.append([fc,energy]);refs.append(np.stack([s.real,s.imag]))
        details.append([k,regime,device])
    return np.asarray(out,'f4'),np.asarray(labels,'f4'),np.asarray(details),np.asarray(refs,'f4')
def synth():
    check()
    with ProcessPoolExecutor(12) as ex:
        for task in (3,4):
            q=list(ex.map(frame,[(device,task) for device in range(GROUPS)]))
            x,y,attr,ref=[np.concatenate(a) for a in zip(*q)]
            assert np.isfinite(x).all() and np.isfinite(ref).all()
            out=D/('t%d.npy'%task)
            with out.open('xb') as h:np.save(h,x[:,0] if task==4 else x)
            with (D/('y%d.npz'%task)).open('xb') as h:np.savez(h,y=y,mod=attr[:,0],regime=attr[:,1],group=attr[:,2],ref=ref)
            print('challenge T',task,len(x),sha(out),flush=True)
    print('DONE')
if __name__=='__main__':
    if sys.argv[1]=='commit':commit()
    else:synth()
