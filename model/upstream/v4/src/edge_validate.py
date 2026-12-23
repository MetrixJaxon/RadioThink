"""Development-only operating weights and immutable checkpoint ledger for v4 spectral refinement."""
from edge_data import R,F,B,DEV
from edge_net import BRANCH,models,average
import numpy as np
import torch, json, hashlib,time
from score import policy, summary
from pathlib import Path
def choose(panel):
    # Each action is scored on all validation records, not just selected cases.
    # Equal domain weight. Exclude a mixture that regresses by >2% in any domain.
    values=np.array([0.,.25,.5,.75,1.],dtype='f4')
    risk=np.array([[summary(y,a+(b-a)*u)['mae'] for u in values] for y,a,b in panel])
    ok=(risk<=risk[:,0:1]*1.02+1.e-10).all(0)
    avg=risk.mean(0)
    idx=np.argmin(np.where(ok,avg,np.inf),axis=0)
    return values[idx].tolist(),dict(mae_by_dataset_by_blend=risk.tolist(),eligible=ok.tolist())
@torch.no_grad()
def validate(mode):
    log={};alpha={};device='cuda:0'
    readers={branch:models(mode,branch,device) for branch in BRANCH}
    pools={k:[] for k in readers}
    for t in DEV:
        q=np.load(B/'artifacts/predictions'/(mode+'_'+t+'.npz'))
        post=policy(dict(q),2,0.)[2]
        y=np.load(B/'stage/packed'/(t+'_supervision.npz'))['y']
        for a in range(2):
            ft=[torch.from_numpy(np.load(F/'stage'/t/(mode+'_'+str(a)+'_'+k+'.npy'))).cuda() for k in ('profile','aux')]
            for branch in (['base'] if a==0 else list(BRANCH[1:])):
                u=torch.cat([average(readers[branch],x,z) for x,z in zip(ft[0].split(1024),ft[1].split(1024))]).cpu().numpy()
                pools[branch].append((y,post[:,a],u))
    for branch in BRANCH:
        alpha[branch],log[branch]=choose(pools[branch])
    print(mode,alpha)
    return alpha,log
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def commit():
    target=F/'config/frozen.json'
    if target.exists():
        assert all(sha(R/k)==h for k,h in json.loads(target.read_text())['files'].items())
        print('already frozen');return
    paths={}
    for d in sorted((F/'weights').glob('*')):
        p=d/'best.pt'
        assert sha(p)==json.loads((d/'complete.json').read_text())['sha256']
        paths[str(p.relative_to(R))]=sha(p)
    assert len(paths)==24
    for name in ['edge_validate','edge_train','edge_data','edge_net','edge_features','edge_live','edge_evaluate','parameters_live']:
        p=R/'src'/(name+'.py')
        paths[str(p.relative_to(R))]=sha(p)
    previous=json.loads((B/'config/frozen_manifest.json').read_text())['files']
    assert all(sha(R/k)==h for k,h in previous.items())
    paths.update(previous)
    coef={};risks={}
    for m in ('fusion','physics'):coef[m],risks[m]=validate(m)
    log=F/'config/validation.json'
    log.write_text(json.dumps( dict(dev=DEV,grid=[0,.25,.5,.75,1.],risk=risks),indent=2))
    paths[str(log.relative_to(R))]=sha(log)
    with target.open('x') as h:
        json.dump(dict(files=paths,weights=coef,time=time.time(),scope='Exploratory after v4b. Conditional spectral readouts. B210 previously seen. Fixed by dev MAE and 2% per-domain guard. Prior action policy unchanged. Single-window only.',new_seeds=[3701,4701,5701]),h,indent=2)
    print('FROZEN',len(paths))
if __name__=='__main__':commit()
