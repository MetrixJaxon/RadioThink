"""Merge generation shards and verify index completeness. No label access."""
from pathlib import Path
import sys,os,json,time
import numpy as np
R=Path(__file__).resolve().parents[1];S=R/'stage'
def merge(job):
    d=S/'q'/job['tag']
    files=[d/('%07d.npz'%i) for i in range(0,job['n'],job['stride'])]
    if not all(f.exists() for f in files):return False
    parts=[];a=0;counts={}
    for f in files:
        with np.load(f,allow_pickle=False) as z:
            assert int(z['start'])==a
            assert len(z['qpred'])==int(z['end'])-a
            a=int(z['end'])
            k=str(z['worker']);counts[k]=counts.get(k,0)+len(z['qpred'])
            parts.append({key:z[key] for key in ['qpred','qprob','qhidden','ok','status']})
    assert a==job['n']
    data={k:np.concatenate([p[k] for p in parts]) for k in parts[0]}
    assert data['qhidden'].shape==(a,2560) and np.isfinite(data['qhidden']).all()
    assert np.isfinite(data['qpred']).all()
    assert np.allclose(np.sum(data['qprob'].astype('f4'),axis=-1),data['ok'],atol=.003)
    out=S/'merged'/(job['tag']+'.npz')
    with out.with_suffix('.tmp').open('wb') as h:np.savez(h,**data)
    out.with_suffix('.tmp').replace(out)
    track=dict(items=a,worker_counts=counts,valid_json=int(data['status'][:,0].sum()),skipped_rolloff=int(data['status'][:,1].sum()),unexpected_relook=int(data['status'][:,2].sum()))
    (R/'artifacts'/('extract_'+job['tag']+'.json')).write_text(json.dumps(track,indent=2))
    print(job['tag'],a,track['valid_json'],len(counts),flush=True)
    return True
if __name__=='__main__':
    m=S/'merged';m.mkdir(exist_ok=True)
    suffix=os.environ.get('RT4_QUEUE','');assert suffix in ('','_b')
    jobs=[json.loads(p.read_text()) for p in sorted((R/('control/queue'+suffix)).glob('*.json'))]
    assert len(jobs)==(3 if suffix else 10)
    for count in range(801):
        pending=[j for j in jobs if not (m/(j['tag']+'.npz')).exists()]
        if not pending:break
        for job in pending:merge(job)
        time.sleep(6)
    else:raise TimeoutError('check missing shards')
    print('COMMITTED',sum(j['n'] for j in jobs))

