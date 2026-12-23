"""Strictly causal, pre-Qwen hardware compensation. No gradient or label access.
Optional experimental front end. Reset per physical receiver and RF configuration.
"""
import numpy as np
from scipy import fft
from scipy.ndimage import uniform_filter1d
from adaptive_tools import noise_state,as_iq
from physics import as_complex,iq_params,EPS
from serve import normalize
class ReceiverSession:
    def __init__(self,mode='both'):
        if mode not in ('moments','persistent_spurs','both'):raise ValueError(mode)
        self.mode=mode
        self.reset()
    def reset(self):
        self.iq=np.zeros(2,'c8');self.logratio=np.zeros(256,'f4')
        self.n=0;self.count=0
    def process(self,iq):
        x=normalize(iq)
        assert x.ndim==3 and len(x)>0
        z=as_complex(x);mom=iq_params(z)
        contrast,_=noise_state(z)
        # Current window observations only update the next window's state.
        out=[];debug=[]
        for i,cur in enumerate(z):
            q=cur.copy()
            mu=0j;k=0j;fraction=0.
            if self.mode in ('moments','both') and self.count>=8:
                mu=self.iq[0];w=self.iq[1]
                k=w/(1+np.sqrt(max(0.,1-abs(w)**2)))
                q-=mu
                q-=k*q.conj()
            if self.mode in ('persistent_spurs','both') and self.n>=8:
                # Only suppress narrow peaks recurring asymmetrically at stable baseband frequencies.
                tone=np.maximum(self.logratio-.20,0)
                gain=np.exp(-.5*np.minimum(tone,2.))
                fraction=float(np.mean(gain<.999))
                taper=np.interp(np.arange(1024)/4.,np.arange(256),gain,period=256)
                q=fft.ifft(fft.fft(q)*taper).astype('c8')
            out.append(q);debug.append([self.n,self.count,abs(mu),abs(k),fraction])
            if abs(mom[i,1])<.30 and abs(mom[i,0])<.22:
                self.count+=1
                self.iq+=(mom[i]-self.iq)/min(self.count,32)
            self.n+=1
            self.logratio+=(np.clip(np.log(contrast[i]+EPS),-1.,2.)-self.logratio)/min(self.n,32)
        return normalize(as_iq(np.stack(out))),np.asarray(debug)
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('iq');p.add_argument('out')
    p.add_argument('--mode',choices=['moments','persistent_spurs','both'],default='both')
    a=p.parse_args()
    q=ReceiverSession(a.mode)
    x=np.load(a.iq,allow_pickle=False,mmap_mode='r')
    if x.ndim!=3 or x.shape[1:]!=(2,1024) or not len(x) or np.iscomplexobj(x):p.error('expected chronological [N,2,1024] IQ')
    v=np.concatenate([q.process(x[i:i+64])[0] for i in range(0,len(x),64)])
    with open(a.out,'xb') as h:np.save(h,v)
