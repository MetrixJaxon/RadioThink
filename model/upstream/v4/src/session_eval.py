"""Separate causal replay. Never used to choose the primary operating mode."""
from pathlib import Path
import numpy as np, sys, hashlib,json
from score import summary,bootstrap,paired
R=Path(__file__).resolve().parents[1];D=R/'session'
MODES=['none','moments','persistent_spurs','both']
TAGS=['b210','challenge','sim_hold']
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def lock():
    for name in ('artifacts','results','config'):(D/name).mkdir(parents=True,exist_ok=True)
    paths=['src/session_eval.py','src/session_adapt.py','src/parameters_live.py','src/serve.py','config/frame_map.json','guarded/config/frozen_manifest.json']
    f={k:digest(R/k) for k in paths}
    with (D/'config/protocol.json').open('x') as u:
        json.dump(dict(version='v4b alternative receiver adaptation, subsequent to static results',inputs='Only earlier windows in the same virtual receiver or physical receiver session. B210 acquisition order reconstructed from script and logs. No frame index or schedule enters the model.',candidates=MODES,tags=TAGS,files=f,
           note='The unadapted route is the primary analysis regardless of outcome. Use first 32 simulated sessions in sim_hold, full challenge and B210.'),u,indent=2)
def bounds(tag):
    if tag=='b210':return [360]
    if tag=='challenge':return [64]*64
    if tag=='sim_hold':return [128]*32
    raise ValueError(tag)
def main(rank,world):
    from session_adapt import ReceiverSession
    from parameters_live import RadioThinkV4
    from serve import normalize
    assert 0<=rank<world
    for k,h in json.loads((D/'config/protocol.json').read_text())['files'].items():assert digest(R/k)==h
    model=RadioThinkV4()
    for tag in TAGS:
        iq=np.load((R/'challenge/stage/t3.npy') if tag=='challenge' else (R/'stage/iq'/(tag+'.npy')),mmap_mode='r')[:,0]
        jobs=bounds(tag)
        for j,n in enumerate(jobs):
            if tag!='b210' and j%world!=rank:continue
            off=sum(jobs[:j]);x=iq[off:off+n]
            # B210 is one continuous receiver session. Apply prefix operations before partitioning by rank.
            local=np.arange(n)
            if tag=='b210':
                local=np.array_split(local,world)[rank]
            dst=D/'artifacts'/('%s_%03d.npz'%(tag,rank if tag=='b210' else j))
            if dst.exists():continue
            out={'index':local+off}
            for m in MODES:
                if m=='none':v=normalize(x)
                else:
                    v,diagnostics=ReceiverSession(m).process(x)
                    out[m+'_diagnostics']=diagnostics[local]
                acc=[]
                for i in range(0,len(local),64):
                    acc.append(model.predict(v[local[i:i+64]],budget=50))
                for k in ('action','pred','base'):
                    out[m+'_'+k]=np.concatenate([u[k] for u in acc])
            with dst.with_suffix('.tmp').open('wb') as h:np.savez_compressed(h,**out)
            dst.with_suffix('.tmp').replace(dst)
            print('DONE',tag,j,len(local))
    print('COMMITTED',rank)
def score():
    results={}
    for t in TAGS:
        parts=[]
        for f in sorted((D/'artifacts').glob(t+'_*.npz')):
            with np.load(f) as q:parts.append(dict(q))
        d={k:np.concatenate([p[k] for p in parts]) for k in parts[0]}
        n=sum(bounds(t))
        assert np.array_equal(d['index'],np.arange(n)),t
        loc=R/'challenge/stage/y3.npz' if t=='challenge' else R/'stage/meta'/(t+'.npz')
        y=np.load(loc)['y'][:n]
        sizes=bounds(t) if t!='b210' else json.loads((R/'config/frame_map.json').read_text())['h2a']
        g=np.repeat(np.arange(len(sizes)),sizes)
        ref=d['none_pred'];out={}
        for m in MODES:
            q=d[m+'_pred'];a=d[m+'_action']
            out[m]=dict(**summary(y,q),n=n,groups=len(sizes),counts=np.bincount(a,minlength=3).tolist(),
                ci95_reduction=bootstrap(y,ref,q,g),change=paired(y,ref,q))
            if m!='none':
                out[m]['mean_attenuated_bin_fraction']=float(d[m+'_diagnostics'][:,-1].mean())
            print(t,m,out[m]['mae'])
        results[t]=out
    (D/'results/metrics.json').write_text(json.dumps(results,indent=2))
    print('COMMITTED')
if __name__=='__main__':
    if sys.argv[1]=='lock':lock()
    elif sys.argv[1]=='score':score()
    else:main(int(sys.argv[1]),int(sys.argv[2]))
