"""Deployment parity for mean-subtracted IQ calibration.
V4's cached calibration tools pass 1e-8 machine residuals as features. The
canonical version resets the three zero moments before both model stages,
without touching the original data or the pre-observation state.
"""
from defs41 import *
from pack41 import encode
from reader import load_reader
from policy import estimate
import torch
@torch.no_grad()
def canonical(name):
    tags=TRAIN if name=='train' else DEV
    x=np.concatenate([features(t) for t in tags])
    root=A/'t3'
    z=np.load(root/(name+'_z.npy'),mmap_mode='r')
    raw=x[:,316:543]
    assert np.allclose(raw,z[:,2,20:247])
    max_in=float(abs(raw[:,223:226]).max())
    assert max_in<1.e-5
    raw[:,223:226]=0.
    parts=np.concatenate([sup(t)[1] for t in tags])
    dest=np.zeros((len(x),4),'f4')
    for k in (range(3) if name=='train' else [-1]):
        ix=np.where(parts==k)[0] if k>=0 else np.arange(len(parts))
        nets=[load_reader(B/'weights'/('physics_%d'%i)/'best.pt','cpu') for i in ([k] if k>=0 else [3,4,5])]
        pred=[estimate(nets,torch.from_numpy(x[i]),[2])[:,0].numpy() for i in np.array_split(ix,1+len(ix)//1024)]
        dest[ix]=np.concatenate(pred)
    cal=encode(2,z[:,0,:4],dest,raw)
    assert np.isfinite(cal).all() and np.count_nonzero(cal[:,243:246])==0
    d=abs(z[:,2,:4]-dest)/SCALE
    # Quantify the sensitivity, using only train/dev labels.
    y=np.load(root/(name+'_targets.npz'))['y']
    orig=loss_np(y,z[:,2,:4])
    new=loss_np(y,dest)
    ashift=abs(new-orig)
    target=root/(name+'_cal.npy')
    with target.with_suffix('.partial').open('wb') as fp:np.save(fp,cal)
    target.with_suffix('.partial').replace(target)
    report=dict(n=len(z),hash=sha(target),largest_removed=max_in,mean_mad_delta=d.mean(0).tolist(),
                original_risk=float(orig.mean()),canonical_risk=float(new.mean()),p99_abs_risk_delta=float(np.quantile(ashift,.99)))
    print(name,report)
    return report
if __name__=='__main__':
    torch.set_num_threads(5)
    dump(R/'tests/centered.json',{k:canonical(k) for k in ['dev','train']})
