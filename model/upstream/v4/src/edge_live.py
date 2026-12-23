"""RadioThink v4 with optional rate-conditioned spectral refinement. Live signals only."""
from pathlib import Path
import numpy as np
import torch,json,argparse
from edge_net import F,models,average,evidence
from parameters_live import RadioThinkV4,normalize,OnlineSession
def approx_esn0(y):
    # For RRC signals with a locally flat background. A diagnostic, not a new training target.
    return y[:,1]+10*np.log10(1+y[:,2].clip(0,1))
class SpectralVerification:
    def __init__(self,mode='fusion',device='cuda:0'):
        self.device=device
        self.w=json.loads((F/'config/frozen.json').read_text())['weights'][mode]
        self.est={k:models(mode,k,device) for k in ('base','cycle')}
    def apply(self,x,out):
        original=out['pred'].copy()
        proposal=original.copy()
        weight=np.zeros_like(original)
        for a,branch in enumerate(('base','cycle')):
            ix=np.flatnonzero(out['action']==a)
            if not len(ix):continue
            p,b=evidence(x[ix],out['proposal'][ix],out['base'][ix],a==1)
            tensor=[torch.as_tensor(z,device=self.device) for z in (p,b)]
            proposal[ix]=average(self.est[branch],*tensor).cpu().numpy()
            weight[ix]=np.asarray(self.w[branch])
        y=original+weight*(proposal-original)
        assert np.isfinite(y).all()
        return {**out,'pred':y,'before_spectral':original,'spectral_proposal':proposal,
                'spectral_weight':weight,'approx_esn0_db':approx_esn0(y)}
class RadioThinkSpectral:
    def __init__(self,mode='fusion',device='cuda:0',load_backbone=True):
        self.model=RadioThinkV4(mode=mode,device=device,load_backbone=load_backbone)
        self.refiner=SpectralVerification(mode,device)
    def predict(self,iq,budget=50,session=None,v3_cache=None):
        out=self.model.predict(iq,budget=budget,session=session,v3_cache=v3_cache)
        return self.refiner.apply(normalize(iq),out)
def main():
    p=argparse.ArgumentParser()
    p.add_argument('iq');p.add_argument('out')
    p.add_argument('--batch',type=int,default=32)
    p.add_argument('--mode',choices=['fusion','physics'],default='fusion')
    p.add_argument('--budget',type=int,choices=[0,25,50,75,100],default=50)
    p.add_argument('--cpu',action='store_true')
    args=p.parse_args()
    if args.cpu and args.mode!='physics':p.error('use --cpu with --mode physics')
    if Path(args.out).exists():raise FileExistsError(args.out)
    x=np.load(args.iq,mmap_mode='r',allow_pickle=False)
    if x.ndim!=3 or x.shape[1:]!=(2,1024) or not len(x) or args.batch<=0 or np.iscomplexobj(x):
        p.error('expected [N,2,1024] real-valued IQ pairs, batch > 0')
    m=RadioThinkSpectral(mode=args.mode,device='cpu' if args.cpu else 'cuda:0')
    rows=[m.predict(x[i:i+args.batch],args.budget) for i in range(0,len(x),args.batch)]
    d={k:np.concatenate([row[k] for row in rows]) for k in rows[0]}
    with open(args.out,'xb') as f:np.savez_compressed(f,**d)
    print('N',len(x),'actions',np.bincount(d['action'],minlength=4))
if __name__=='__main__':main()
