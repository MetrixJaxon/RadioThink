"""T4 deployment. Carrier refinement always runs, second Qwen pass only on selected windows."""
import argparse
import json
from pathlib import Path
import numpy as np
from t4_qwen import first,second
from v3_bridge import load_v3
from frequency import R, BANDS,features, load_t4, bw_features,recover
from serve import normalize
class AdaptiveRecovery:
    def __init__(self,model=None,guard=True):
        self.model=load_v3() if model is None else model
        self.tools=load_t4()
        from carrier_guard import CarrierGuard
        self.guard=CarrierGuard() if guard else None
        self.policy=json.loads((R/'weights/frequency/policy.json').read_text())
    def predict(self,windows,budget=50):
        x=normalize(windows)
        a,state=first(self.model,x)
        v,c=features(x,a)
        quality=self.tools['center'].predict(v)
        method=quality.argmax(1) if self.guard is None else self.guard.choose(v,c)
        fc=c[np.arange(len(x)),method]
        gain=self.tools['query'].predict(v)
        queried=gain>self.policy['thresholds'][str(budget)]
        idx=np.where(queried)[0]
        proposed=a[:,1].copy();bw=a[:,1].copy()
        accepted=np.zeros(len(x),bool)
        if len(idx):
            b=second(self.model,state,idx)
            proposed[idx]=b[:,1]
            verified=self.tools['accept'].predict(bw_features(a[idx],b,v[idx]))>0
            accepted[idx]=verified
            bw[accepted]=proposed[accepted]
        wave=recover(x,fc,bw)
        return dict(recovered=wave,center=fc,bandwidth=bw,candidate_id=method,candidate_name=np.asarray(BANDS)[method],
                     initial_center=a[:,0],welch_center=a[:,9],initial_bandwidth=a[:,1],second_or_initial_bw=proposed,
                     predicted_gain=gain,second_called=queried,second_accepted=accepted)
def main():
    p=argparse.ArgumentParser()
    p.add_argument('iq');p.add_argument('out');p.add_argument('--v4a',action='store_true',help='replay exploratory unguarded carrier policy')
    p.add_argument('--budget',type=int,choices=[0,25,50,75,100],default=50);p.add_argument('--batch',type=int,default=32)
    a=p.parse_args()
    if Path(a.out).exists():raise FileExistsError(a.out)
    x=np.load(a.iq,mmap_mode='r',allow_pickle=False)
    assert x.ndim==3 and x.shape[1:]==(2,1024) and len(x) and a.batch>0
    model=AdaptiveRecovery(guard=not a.v4a)
    rows=[model.predict(x[i:i+a.batch],a.budget) for i in range(0,len(x),a.batch)]
    d={k:np.concatenate([o[k] for o in rows]) for k in rows[0]}
    with open(a.out,'xb') as h:np.savez(h,**d)
    print(len(x),'windows,',d['second_called'].sum(),'second Qwen calls,',d['second_accepted'].sum(),'accepted')
if __name__=='__main__':main()

