"""Distributed inference. Each independent worker claims an immutable IQ-only shard."""
import pathlib, os, json, time, socket, sys, traceback, random, hashlib
import numpy as np
from v3_bridge import R, load_v3, first_pass, torch
SUFFIX=os.environ.get('RT4_QUEUE','')
assert SUFFIX in ('','_b')
Q=R/('control/queue'+SUFFIX);C=R/('control/claimed'+SUFFIX);S=R/'stage'
W=socket.gethostname().split('.')[0]+'_'+os.environ['CUDA_VISIBLE_DEVICES']
def jobs():
    # Same 64-item batches as v3 for direct replay. Larger batches for neutral training data.
    for f in sorted(Q.glob('*.json'),key=lambda f:('raw' not in f.name,f.name)):
        j=json.loads(f.read_text());tag=j['tag']
        folder=S/'q'/tag
        folder.mkdir(parents=True,exist_ok=True)
        left=[k for k in range(0,j['n'],j['stride']) if not (folder/('%07d.npz'%k)).exists()]
        random.Random(140+os.getpid()).shuffle(left)
        for a in left:
            b=min(j['n'],a+j['stride'])
            yield j,a,b,folder/('%07d.npz'%a),C/(tag+'_%07d'%a)
def run():
    C.mkdir(parents=True,exist_ok=True)
    t=time.time();mdl=load_v3();print(W,'loaded',round(time.time()-t,2),torch.cuda.get_device_name())
    bs=256 if torch.cuda.get_device_properties(0).total_memory>50*2**30 else 128
    n=0;idle=time.monotonic()
    while not (R/'control/stop_extraction').exists():
        anywork=False
        for j,a,b,out,cl in jobs():
            if out.exists() or cl.exists():continue
            try:cl.mkdir()
            except FileExistsError:continue
            if out.exists():continue
            (cl/'owner').write_text(W+' '+str(os.getpid()))
            anywork=True;start=time.monotonic()
            x=np.load(S/'iq'/(j['name']+'.npy'),mmap_mode='r')
            rms=np.load(S/'iq'/(j['name']+'_rms.npy'),mmap_mode='r') if j['rms'] else None
            recs=[];i=a
            while i<b:
                stop=min(b,i+(64 if j['rms'] or j['name'] in ['b210','archive'] else bs))
                try:
                    o=first_pass(mdl,np.array(x[i:stop,0],dtype='f4'),None if rms is None else rms[i:stop])
                except torch.OutOfMemoryError:
                    if bs<=64 or j['rms']:raise
                    bs//=2;torch.cuda.empty_cache();print(W,'backoff',bs);continue
                recs.append(o);i=stop
            record={k:np.concatenate([p[k] for p in recs]) for k in recs[0]}
            assert len(record['qpred'])==b-a
            with out.with_suffix('.tmp').open('wb') as h:
                np.savez(h,start=a,end=b,worker=W,**record)
            out.with_suffix('.tmp').replace(out)
            n+=b-a;idle=time.monotonic()
            print(W,j['tag'],a,b,'seconds',round(idle-start,2),'seen',n,'valid',int(record['status'][:,0].sum()),'GiB',round(torch.cuda.max_memory_allocated()/2**30,2))
            if (R/'control/stop_extraction').exists():break
        if not anywork:
            if (R/('control/queue_closed'+SUFFIX)).exists():break
            if time.monotonic()-idle>1300:break
            time.sleep(6)
    print('DONE',W,n)
if __name__=='__main__':run()

