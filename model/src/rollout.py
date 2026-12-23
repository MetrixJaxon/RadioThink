"""Produce an action table on train/dev only for the frozen SFT policy.
This file never reads ground truth. The GRPO program joins rewards separately.
"""
from roll_core import *
import argparse
def inputs(task,split):
    assert split in ('train','dev')
    src=A/('t%d'%task)
    if task==3:
        root=Path(os.environ['RUNTIME'])/'t3'
        if not (root/(split+'_iq.npy')).exists():root=src
        manifest=json.loads((src/(split+'.json')).read_text())
        d={}
        for k in ('iq','z'):
            name=split+'_'+k+'.npy'
            assert (root/name).stat().st_size==(src/name).stat().st_size
            d[k]=np.load(root/name,mmap_mode='c')
        # Align the optional IQ-correction branch with live inference. This
        # leaves STOP, CYCLE, TIME and the input to the decision unchanged.
        path=src/(split+'_cal.npy')
        assert sha(path)==json.loads((R/'tests/centered.json').read_text())[split]['hash']
        d['z'][:,2]=np.load(path,mmap_mode='r')
        return d
    with np.load(src/(split+'_x.npz')) as f:return {k:f[k] for k in ['iq','z0','iq2','z1']}
def forward(net,task,d,idx,dev):
    def get(k):return torch.as_tensor(d[k][idx],device=dev)
    iq_b=get('iq')
    pre=(iq_b.ndim==3 and tuple(iq_b.shape[1:])==(81,2560))
    if task==3:return all3(net,iq_b,get('z'),allow_preencoded=pre)
    return all4(net,iq_b,get('z0'),get('iq2'),get('z1'),allow_preencoded=pre)
@torch.no_grad()
def test(net,task,d,n,dev):
    def get(k):return torch.as_tensor(d[k][:n],device=dev)
    pre=(d['iq'].ndim==3 and tuple(d['iq'].shape[1:])==(81,2560))
    out=forward(net,task,d,slice(0,n),dev)
    p=LastPolicy(net,task,True).to(dev).eval()
    s=p(out['state'])
    # Changing the policy branch may never change the SFT numeric path.
    assert p.ff.down_proj.b.weight.data_ptr()!=decoder(net).layers[-1].mlp.down_proj.b.weight.data_ptr()
    if task==3:
        dv=float((s-out['values']).abs().max())
        z=get('z');x=get('iq')
        report={}
        for j in (1,2,3):
            a=torch.full((n,),j,dtype=torch.long,device=dev)
            b,v,u=net(x,z[:,0],z[:,j],a,allow_preencoded=pre)
            report[str(j)]=dict(base=float(((b-out['pred'][:,0])/net.scale).abs().max()),v=float((v-out['values']).abs().max()),post=float(((u-out['pred'][:,j])/net.scale).abs().max()))
            assert max(report[str(j)].values())<.021,report
        ab,vv,_=net(x,z[:,0],z[:,1],a,allow_preencoded=pre)
        bb,ww,_=net(x,z[:,0],z[:,1]+1.,a,allow_preencoded=pre)
        assert torch.equal(vv,ww) and torch.equal(ab,bb)
    else:
        ref=flat4(net(get('iq'),get('z0'),get('iq2'),get('z1'),allow_preencoded=pre))
        dv=float((s[:,0]-out['flat'][:,K+1]).abs().max())
        report=dict(max=float((ref-out['flat']).abs().max()))
        assert report['max']<.021,report
    assert dv<.006,dv
    print('CACHE_CHECK',report,'policy_reconstruction',dv)
    return dict(cached=report,policy_reconstruction=dv)
def work(a):
    dev=torch.device('cuda:0')
    d=A/'roll'/a.run
    if a.check:d=A/'prototype'/a.run
    d.mkdir(exist_ok=True,parents=True)
    t=time.time()
    init_seed(4683)
    net,_=get_sft(a.run,a.task,dev,allow_trial=a.check)
    assert net.rfnet.big
    print('READY',a.run,round(time.time()-t,2))
    for split in ['dev','train']:
        x=inputs(a.task,split);n=len(x['iq'])
        if split=='dev':
            checks=test(net,a.task,x,min(8,a.batch),dev)
            dump(d/('test_%d.json'%a.rank),checks)
        total=0;start=time.time()
        parent_sha=sha(W/a.run/'best.pt')
        for i in range(a.rank*a.chunk,n,a.chunk*a.world):
            where=d/('%s_%06d.npz'%(split,i))
            prov_p=where.with_suffix('.provenance.json')
            prov=dict(run=a.run,task=a.task,split=split,offset=i,count=min(a.chunk,n-i),parent_sha256=parent_sha)
            if a.resume and where.exists() and prov_p.exists() and json.loads(prov_p.read_text())==prov:continue
            rows=[]
            for s in range(i,min(n,i+a.chunk),a.batch):
                rows.append(npbatch(forward(net,a.task,x,slice(s,min(s+a.batch,n,i+a.chunk)),dev)))
            out=concat_np(rows)
            save(where,**out)
            dump(prov_p,prov)
            total+=len(out['state'])
            print(split,'offset',i,'done',total,'sps',round(total/(time.time()-start),1),'GiB',round(torch.cuda.max_memory_allocated()/2**30,2))
            if a.check:break
    print('DONE')
def collect(a):
    d=A/'roll'/a.run
    for split in ['dev','train']:
        count=(22528 if split=='dev' else 236600) if a.task==3 else (1536 if split=='dev' else 14329)
        chunks=[]
        for i in range(0,count,a.chunk):
            with np.load(d/('%s_%06d.npz'%(split,i))) as f:
                c=dict(f);assert all(len(v)==min(a.chunk,count-i) for v in c.values())
                chunks.append(c)
        data=concat_np(chunks)
        assert data['state'].shape==(count,2560)
        save(d/(split+'.npz'),**data)
        print(split,count)
    digest=sha(W/a.run/'best.pt')
    assert digest==json.loads((W/a.run/'done.json').read_text())['sha256']
    dump(d/'complete.json',dict(parent_hash=digest,train=sha(d/'train.npz'),dev=sha(d/'dev.npz'),worker_checks=[json.loads(p.read_text()) for p in sorted(d.glob('test_*.json'))]))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('run');p.add_argument('task',type=int,choices=[3,4])
    p.add_argument('--rank',type=int,default=0);p.add_argument('--world',type=int,default=1)
    p.add_argument('--chunk',type=int,default=2048);p.add_argument('--batch',type=int,default=64)
    p.add_argument('--check',action='store_true');p.add_argument('--collect',action='store_true');p.add_argument('--resume',action='store_true')
    a=p.parse_args();assert 0<=a.rank<a.world
    if a.collect:collect(a)
    else:work(a)
