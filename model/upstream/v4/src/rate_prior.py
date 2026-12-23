"""Shape-constrained symbol-rate evidence, v4b. Blind to label sets and device identity.
The squared RRC pulse response has a raised-cosine spectral envelope. We fit templates
at continuous-scale spacing with an independently estimated background. This is a
safeguard, not an assumption that every signal is RRC.
"""
from functools import lru_cache
import numpy as np
from scipy.ndimage import uniform_filter1d
from pathlib import Path
from physics import as_complex,pwelch,strip,cat,EPS,db
@lru_cache(maxsize=1)
def dictionary():
    # 0.0025 cycles/sample grid. No restriction to known modulation rates.
    r=np.linspace(.015,.5,195,dtype='f4')
    a=np.linspace(.035,.995,13,dtype='f4')
    grid=np.arange(129,dtype='f4')/256
    t=(2*grid[None,None,:]/r[:,None,None]-1)/a[None,:,None]
    shapes=.5*(1+np.cos(np.pi*(np.clip(t,-1.,1.)+1)/2))
    shapes=shapes.reshape(-1,129)
    # Approximated Welch spectral window. No file, receiver or class-specific template.
    shapes=np.pad(shapes,((0,0),(1,1)),mode='edge')
    shapes=(shapes[:,2:]+4*shapes[:,1:-1]+shapes[:,:-2])/6.
    shapes/=np.linalg.norm(shapes,axis=1,keepdims=True)
    return r,a,np.ascontiguousarray(shapes,dtype='f4')
def shape_prior(x):
    z=strip(as_complex(x))
    ps=pwelch(z)
    signed=np.stack([ps[:,:129],ps[:,(-np.arange(129))%256]],axis=1)
    fold=signed.mean(1)
    fold[:,0]=.5*(fold[:,1]+fold[:,2])
    floor=np.median(fold[:,99:],axis=1,keepdims=True)
    v=np.maximum(fold-floor,0)
    # Limit impulsive narrow lines before comparing the spectral envelope.
    w=uniform_filter1d(v,5,axis=1,mode='nearest')
    top=np.sort(w,axis=1)[:,-5:].mean(1,keepdims=True)
    v=np.minimum(v,np.maximum(1.6*top,EPS))**.5
    v=v/(np.linalg.norm(v,axis=1,keepdims=True)+EPS)
    r,a,sh=dictionary()
    templates=np.sqrt(sh)
    templates/=np.linalg.norm(templates,axis=1,keepdims=True)
    scores=(v@templates.T).reshape(len(v),len(r),len(a))
    best=scores.reshape(len(v),-1).argmax(1)
    i=best//len(a);j=best%len(a);idx=np.arange(len(i))
    pooled=scores.max(2)
    peak=pooled[idx,i]
    left=pooled[idx,(i-1).clip(min=0)];right=pooled[idx,(i+1).clip(max=len(r)-1)]
    delta=.5*(right-left)/np.maximum(2*peak-left-right,1.e-7)
    f=(r[i]+delta.clip(-.5,.5)*(r[1]-r[0])).clip(0.015,.5)
    spread=pooled>=(peak[:,None]-.0025)
    lo=r[np.argmax(spread,1)];hi=r[len(r)-1-np.argmax(spread[:,::-1],1)]
    snr=db((np.maximum(ps.mean(1)-floor[:,0],EPS))/(floor[:,0]*f*(1+a[j])+EPS))
    imbalance=(abs(signed[:,0]-signed[:,1]).mean(1)/(fold.mean(1)+EPS))
    return cat(f,a[j],peak,lo,hi,snr,imbalance,db(floor[:,0]),db(top[:,0]))
def safe_anchors(base,profile,cycle=None):
    # Shape-based estimates alone are weak for severe frequency selectivity or deep fades.
    r,alpha,confidence,lo,hi,snr,imbalance,nfloor,ntop=profile.T
    area=base[:,0]
    anchor=r.copy()
    width=hi-lo
    if cycle is None:return anchor
    # Use the sharp line only when a physically independent bandwidth prior agrees.
    pick=cycle[:,9];ratio=cycle[:,10];merit=cycle[:,11]
    simple=cycle[:,3];power=cycle[:,4]
    valid=(abs(pick-r)<np.maximum(.012,r*.25))&(ratio>1.5)&(merit>9.)
    ok=(abs(simple-r)<np.maximum(.012,r*.25))&(power>1.5)
    return np.where(ok,simple,np.where(valid,pick,anchor))
if __name__=='__main__':
    import sys
    root=Path(__file__).resolve().parents[1]
    for tag in sys.argv[1:]:
        x=np.load(root/'stage/iq'/(tag+'.npy'),mmap_mode='r')
        prof=np.concatenate([shape_prior(x[i:i+512,0]) for i in range(0,len(x),512)])
        out=root/'stage/shape'
        out.mkdir(exist_ok=True)
        np.save(out/(tag+'.npy'),prof)
        if tag.endswith('_dev'):
            y=np.load(root/'stage/meta'/(tag+'.npz'))['y'][:,0]
            z=np.load(root/'stage/tools'/(tag+'.npz'))
            for value in [prof[:,0],safe_anchors(z['base'],prof,z['cycle'])]:
                print(tag,np.mean(abs(value-y)),np.mean(abs(value-y)<.05*y),np.quantile(abs(value-y),[.5,.9,.99]))
        print('packed',tag,len(x))

