from defs41 import *
from t4phy41 import *
from concurrent.futures import ProcessPoolExecutor
import sys
def part(x):
    i,v,ref=x
    d=build4(v)
    label=score_candidates(d,ref)
    return i,d,label
def make(tag,workers):
    assert tag in ('train','dev')
    src=V/'stage/t4'
    x=np.load(src/(tag+'_input.npz'))['iq']
    labels=np.load(src/(tag+'_targets.npz'))
    ref=labels['ref'];start=time.time();n=len(x)
    rows=[]
    with ProcessPoolExecutor(workers) as ex:
        for i,d,q in ex.map(part,[(i,x[i:i+64],ref[i:i+64]) for i in range(0,n,64)]):
            assert i==64*len(rows)
            rows.append((d,q))
            if i%2048==0:print(tag,i,round(time.time()-start,1))
    dest=A/'t4';dest.mkdir(exist_ok=True)
    d={k:np.concatenate([r[0][k] for r in rows]) for k in rows[0][0]}
    q=np.concatenate([r[1] for r in rows])
    assert np.isfinite(q).all() and all(np.isfinite(v).all() for v in d.values())
    assert np.max(abs(d['iq']-x))<1.e-4
    save(dest/(tag+'_x.npz'),**d)
    save(dest/(tag+'_y.npz'),quality=q,fc=labels['fc'].astype('f4'),bw=labels['bw'].astype('f4'),ref=ref.astype('f4'))
    if tag=='train':
        z=np.stack([d['z0'],d['z1']],1)
        save(R/'config/stats4.npz',mu=z.mean(0,dtype='f8').astype('f4'),std=z.std(0,dtype='f8').clip(1.e-7).astype('f4'))
    info=dict(n=n,mode=tag,elapsed=time.time()-start,all_candidates=ALL,mae_fc=np.abs(d['cand']-labels['fc'][:,None]).mean(0).tolist(),
              coarse_bw=float(abs(d['z0'][:,1]-labels['bw']).mean()),rho64=q[:,:,0].mean(0).tolist(),rho1024=q[:,:,1].mean(0).tolist(),
              oracle0=float(q[:,:K,1].max(1).mean()),oracle1=float(q[:,:,1].max(1).mean()),
              files={t:sha(dest/(tag+'_'+t+'.npz')) for t in ['x','y']})
    dump(dest/(tag+'.json'),info)
    print('OK',tag,len(x),np.round(info['rho1024'],4),info['oracle0'],info['oracle1'])
if __name__=='__main__':make(sys.argv[1],int(sys.argv[2]))
