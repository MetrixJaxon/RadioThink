"""Freeze the trained artifacts before generating test predictions. No target labels here."""
from pathlib import Path
import argparse,time,hashlib,json
import numpy as np,torch
from data import R,S,TRAIN,DEV,TEST,ACTIONS,COL
from reader import MODELS,load_reader
from policy import load_policy,estimate
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for x in iter(lambda:f.read(2**20),b''):h.update(x)
    return h.hexdigest()
def freeze():
    files={}
    for name in list('%s_%d'%(m,j) for m in MODELS for j in range(6))+['policy_'+m for m in MODELS if m!='neural']:
        p=R/'weights'/name
        report=json.loads((p/'complete.json').read_text())
        ck=p/'best.pt';assert report['sha256']==sha(ck)
        files[str(ck.relative_to(R))]=report['sha256']
    for k in ('reader.py','physics.py','policy.py','data.py','v3_bridge.py','simulator.py','train_reader.py','train_policy.py','serve.py'):
        files['src/'+k]=sha(R/'src'/k)
    files['config/protocol.json']=sha(R/'config/protocol.json')
    path=R/'config/frozen_manifest.json'
    if path.exists():
        assert files==json.loads(path.read_text())['files']
    else:
        with path.open('x') as f:json.dump(dict(files=files,server_time=time.time(),hardware_used_for_training=False),f,indent=2)
    print('FROZEN',len(files))
@torch.no_grad()
def predict(mode,device='cuda:0'):
    assert (R/'config/frozen_manifest.json').exists()
    readers=[load_reader(R/'weights'/('%s_%d'%(mode,k))/'best.pt',device) for k in [3,4,5]]
    dst=R/'artifacts'/'predictions';dst.mkdir(exist_ok=True)
    if mode!='neural':
        w=R/'weights'/('policy_'+mode)
        ctrl,th=load_policy(w/'best.pt',device)
    for tag in DEV+TEST:
        x=torch.from_numpy(np.load(S/'packed'/(tag+'_x.npy'),mmap_mode='c')).to(device)
        nv=1 if mode=='neural' else (3 if tag=='b210' else 4)
        pred=torch.cat([estimate(readers,xx,range(nv)) for xx in x.split(1024)])
        out={'potential':pred.cpu().numpy()}
        if mode!='neural':
            util=ctrl.values(x,pred[:,0])
            gains=torch.stack([ctrl.gain(x,pred[:,0],pred[:,i],i) for i in range(1,nv)],1)
            out.update(value=util[:,:nv-1].cpu().numpy(),adv=gains.cpu().numpy())
            if tag.startswith('sim'):
                x[:,COL['calibrate']]=torch.as_tensor(np.load(S/'packed'/(tag+'_causal.npy')),device=device)
                pred2=torch.cat([estimate(readers,xx,[2])[:,0] for xx in x.split(1024)])
                out.update(causal=pred2.cpu().numpy(),causal_adv=ctrl.gain(x,pred[:,0],pred2,2).cpu().numpy())
            # Pre-observation invariance, including time and receiver correction state.
            x[:,225:816]=float('nan')
            assert torch.allclose(ctrl.values(x,pred[:,0]),util,rtol=1.e-4,atol=1.e-5)
            check=estimate(readers,x[:128],[0])[:,0]
            assert torch.allclose(check,pred[:128,0],atol=.0005,rtol=1.e-4)
        assert all(np.isfinite(a).all() for a in out.values())
        pp=dst/(mode+'_'+tag+'.npz')
        with pp.with_suffix('.tmp').open('wb') as f:np.savez_compressed(f,**out)
        pp.with_suffix('.tmp').replace(pp)
        print(mode,tag,pred.shape)
    print('DONE',mode)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['freeze']+list(MODELS))
    arg=p.parse_args()
    if arg.mode=='freeze':freeze()
    else:predict(arg.mode)

