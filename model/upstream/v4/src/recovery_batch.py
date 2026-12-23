"""Optional throughput mode for recorded data only.
Park only the selected Qwen contexts, never a future waveform. Restore input order.
This does not replace the immediate-response streaming interface.
"""
import torch
from pathlib import Path
import numpy as np
import argparse,time
from frequency_live import AdaptiveRecovery
from t4_qwen import first,second
from serve import normalize
from frequency import features,BANDS,bw_features,recover
def concat(items):
    if not items:raise ValueError('no items')
    return {k:np.concatenate([a[k] for a in items]) for k in items[0]}
def gather(st,ids):
    p,t,c,z,x,coarse,fc=st
    sel=torch.as_tensor(ids,dtype=torch.long,device=z.device)
    return ([p[i] for i in ids],[t[i] for i in ids],
            c.index_select(0,sel),z.index_select(0,sel),x[ids],coarse[ids],fc[ids])
def merge(seq):
    p,t,c,z,x,coarse,fc=zip(*seq)
    return ([k for block in p for k in block],[k for block in t for k in block],
            torch.cat(c,dim=0),torch.cat(z,dim=0),np.concatenate(x),np.concatenate(coarse),np.concatenate(fc))
class BatchedRecovery(AdaptiveRecovery):
    @torch.inference_mode()
    def forward_group(self,windows,batch,budget):
        if batch<=0 or len(windows)==0 or np.iscomplexobj(windows):raise ValueError('expected real-valued IQ and positive batch size')
        x=normalize(windows)
        if x.ndim!=3:raise ValueError('expected [N,2,1024]')
        metadata=[];queue=[];where=[];zindex=[]
        for i in range(0,len(x),batch):
            v=x[i:i+batch]
            a,ctx=first(self.model,v)
            f,c=features(v,a)
            method=self.guard.choose(f,c)
            fc=c[np.arange(len(v)),method]
            gain=self.tools['query'].predict(f)
            called=gain>self.policy['thresholds'][str(budget)]
            ids=np.flatnonzero(called)
            metadata.append(dict(info=a,features=f,center=fc,candidate_id=method,
                candidate_name=np.asarray(BANDS)[method],initial_center=a[:,0],welch_center=a[:,9],
                initial_bandwidth=a[:,1],predicted_gain=gain,second_called=called))
            if len(ids):
                where.append(ids+i);queue.append(gather(ctx,ids))
            del ctx
        out=concat(metadata)
        a=out.pop('info');f=out.pop('features')
        bw=a[:,1].copy();proposed=bw.copy()
        accepted=np.zeros(len(x),bool)
        if queue:
            together=merge(queue);queue.clear()
            order=np.concatenate(where)
            assert np.array_equal(order,np.flatnonzero(out['second_called']))
            for start in range(0,len(order),batch):
                selected=order[start:start+batch]
                which=np.arange(start,start+len(selected))
                b=second(self.model,together,which)
                verified=self.tools['accept'].predict(bw_features(a[selected],b,f[selected]))>0.
                accepted[selected]=verified;proposed[selected]=b[:,1]
                zindex.append(len(selected))
            bw[accepted]=proposed[accepted]
        assert np.all(accepted<=out['second_called'])
        wave=recover(x,out['center'],bw)
        out.update(recovered=wave,bandwidth=bw,second_or_initial_bw=proposed,second_accepted=accepted)
        return out,zindex
    def predict_grouped(self,x,batch=32,group=192,budget=50):
        if not len(x) or batch<=0 or group<batch or group%batch!=0:raise ValueError('group must be a positive multiple of batch')
        out=[];events=[]
        for i in range(0,len(x),group):
            z,n=self.forward_group(x[i:i+group],batch,budget)
            out.append(z);events.extend(n)
        return concat(out),events
def main():
    p=argparse.ArgumentParser()
    p.add_argument('iq');p.add_argument('out')
    p.add_argument('--group',type=int,default=192,help='maximum pending windows, a multiple of the first-pass batch')
    p.add_argument('--batch',type=int,default=32)
    p.add_argument('--budget',type=int,default=50,choices=(0,25,50,75,100))
    opt=p.parse_args()
    if Path(opt.out).exists():raise FileExistsError(opt.out)
    x=np.load(opt.iq,mmap_mode='r',allow_pickle=False)
    model=BatchedRecovery()
    d,c=model.predict_grouped(x,batch=opt.batch,group=opt.group,budget=opt.budget)
    with open(opt.out,'xb') as p:np.savez(p,**d)
    print('windows',len(x),'second requests',int(d['second_called'].sum()),'second decoder batches',c,'accepted',int(d['second_accepted'].sum()))
if __name__=='__main__':main()
