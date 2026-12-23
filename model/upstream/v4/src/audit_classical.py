"""Standalone correction of the external control only, never consumed by a policy."""
import json,numpy as np
from pathlib import Path
from scipy import signal
R=Path(__file__).resolve().parents[1];S=R/'stage'
V=Path((R/'config/parent_dir.txt').read_text().strip())
def exact(x):
    z=x[:,0].astype(float)+1j*x[:,1].astype(float)
    f,p=signal.welch(z,fs=1.,window='hann',nperseg=256,noverlap=128,return_onesided=False,axis=-1)
    f=np.fft.fftshift(f);p=np.fft.fftshift(p,axes=-1)
    freq=np.fft.rfftfreq(1024);mask=(freq>=.02)&(freq<=.48)
    rows=[]
    for wave,a in zip(z,p):
        a=np.convolve(a,np.ones(5)/5,mode='same')
        floor=np.percentile(a,15)
        width=np.mean(a>=floor+.25*max(a.max()-floor,1.e-12))
        sq=abs(wave)**2
        cyc=abs(np.fft.rfft(sq-sq.mean()))[mask]
        r=freq[mask][cyc.argmax()] if cyc.max()>3.5*np.median(cyc) else width
        pin=a[abs(f)<=max(.45*r,.05)].mean()
        pout=np.percentile(a,20)
        snr=np.clip(10*np.log10(max((pin-pout)/max(pout,1.e-12),1.e-3)),-20,35)
        rows.append([r,snr])
    return np.asarray(rows)
out={'note':'Only the old_dsp comparison SNR column in metrics.json used unsmoothed bins. This independent replay follows the original smoothed 5-bin Welch control. No fitted input is changed.'}
for tag in ('archive','source_hold','sim_hold','b210'):
    x=np.load(S/'iq'/(tag+'.npy'),mmap_mode='r')
    pred=np.concatenate([exact(x[k:k+256,0]) for k in range(0,len(x),256)])
    y=np.load(S/'meta'/(tag+'.npz'))['y']
    out[tag]=dict(mae=np.mean(abs(pred-y[:,:2]),axis=0).tolist(),r2=(1.-np.mean((pred-y[:,:2])**2,0)/np.var(y[:,:2].astype(float),0)).tolist())
assert round(out['b210']['mae'][1],3)==1.983 and round(out['b210']['mae'][0],5)==.04341
(R/'results/classical_replay.json').write_text(json.dumps(out,indent=2)); print('PASS',out['b210'])

