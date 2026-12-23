"""Construct a decision panel for the frequency task with centered and shifted records."""
import numpy as np,os,hashlib,json
from pathlib import Path
from simulator import rrc, symbols, cn, rms, profile, L
from scipy.signal import upfirdn
from concurrent.futures import ProcessPoolExecutor
R=Path(__file__).resolve().parents[1]
V=Path((R/'config/parent_dir.txt').read_text().strip())
B=V.parent/'usrp_b210_ota_20261215'
D=R/'stage/t4';D.mkdir(exist_ok=True)
def old(panel,split):
    z=np.load(panel/'val_panels/task3_4_param_recovery_panel.npz')
    out={}
    for key,new in [('cor_iq','x'),('ref_iq','ref'),('fc_norm','fc'),('bw_norm','bw'),('fs_hz','fs'),('fs_known','known'),('len','length'),('rms','rms')]:
        out[new]=z['bridge_'+split+'_'+key]
    return out
def one_group(arg):
    seed,kind=arg
    p=profile(seed,kind=='hold')
    g=np.random.default_rng(np.random.SeedSequence([seed,1548]))
    axis=np.arange(1024)
    out=[]
    for _ in range(64):
        ratio=g.uniform(.045,.25)
        roll=g.uniform(.075,.94)
        k=int(g.integers(0,7))
        bw=ratio*(1+roll)
        t=(axis*ratio+11.+g.random())*L
        wave=upfirdn(rrc(roll),symbols(g,k,int(t[-1]/L)+16),up=L)
        j=t.astype(int)
        u=wave[j]*(1-t+j)+wave[j+1]*(t-j)
        u+=p['multipath']*cn(g,1)*np.roll(u,int(g.integers(1,7)))
        u/=rms(u)
        sel=g.random()
        fc=0. if sel<.18 else (g.uniform(-.017,.017) if sel<.38 else g.choice([-1.,1.])*g.uniform(.019,.215))
        v=u*np.exp(1j*(2*np.pi*fc*axis+np.cumsum(g.normal(0,p['sigma'],1024))))
        v=v/(1+(abs(v)/p['pa'])**4)**.25
        v=(1+p['gain'])*v.real+1j*(1-p['gain'])*(v.imag*np.cos(p['iq_rad'])+v.real*np.sin(p['iq_rad']))
        v+=complex(p['dc_re'],p['dc_im'])
        v+=cn(g,1024)*10**(-g.uniform(-2.,28.)/20)
        if g.random()<.23:
            # Optional adjacent interferer, identified independently of class.
            end=(.36 if fc<0 else -.36)+g.uniform(-.04,.04)
            v+=np.exp(2j*np.pi*end*axis)*g.uniform(.06,.41)
        v/=rms(v)
        out.append((np.stack([v.real,v.imag]),np.stack([u.real,u.imag]),fc,bw))
    return out
def generate(where):
    name,n,seed=where
    with ProcessPoolExecutor(12) as ex:
        rows=[r for block in ex.map(one_group,[(seed+i,name) for i in range(n)]) for r in block]
    x,ref,fc,bw=zip(*rows)
    count=len(rows)
    return dict(x=np.asarray(x,'f4'),ref=np.asarray(ref,'f4'),fc=np.asarray(fc),bw=np.asarray(bw),
        fs=np.zeros(count),length=np.full(count,1024),known=np.zeros(count),rms=np.ones(count),
        group=np.repeat(seed+np.arange(n),64))
def build():
    # v3 trained archives and their original 2041 supervised fit-side records.
    train=old(V,'fit')
    train['group']=np.arange(len(train['x']))
    sim=generate(('train',192,811000))
    sets={'train':{k:np.concatenate([train[k],sim[k]],axis=0) for k in train},
          'dev':generate(('dev',24,881000)),'hold':generate(('hold',32,991000)),
          'archive':old(V,'eval'),'b210':old(B,'eval')}
    all_sigs={};stats={}
    for name,rows in sets.items():
        n=len(rows['fc'])
        assert rows['ref'].shape==rows['x'].shape==(n,2,1024)
        def hashes(x):
            return set(hashlib.sha256(np.where(t==0,0,t).astype('<f2').tobytes()).hexdigest() for t in x)
        all_sigs[name]=hashes(rows['x'])|hashes(rows['ref'])
        # Labels and references are physically separated from the model input.
        np.savez(D/(name+'_targets.npz'),ref=rows['ref'],fc=rows['fc'],bw=rows['bw'],fs=rows['fs'],group=rows.get('group',np.arange(n)))
        np.savez(D/(name+'_input.npz'),iq=rows['x'],cond=np.stack([rows[k] for k in ('fs','known','length','rms')],axis=1).astype('f4'))
        stats[name]={'n':n,'centered':int((rows['fc']==0).sum()),'near_center':int((abs(rows['fc'])<.02).sum())}
        print(name,stats[name])
    for k in all_sigs:
        for j in all_sigs:
            if k!=j:assert not all_sigs[k]&all_sigs[j],(k,j)
    stats['fp16_train_eval_overlap']=0
    (R/'results/t4_build.json').write_text(json.dumps(stats,indent=2))
    print('COMMITTED')
if __name__=='__main__':build()

