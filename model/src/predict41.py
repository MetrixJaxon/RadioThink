"""Sealed inference. No training targets or held-out labels are read.
Offline replay computes every available suffix for paired random/forced controls.
The separate live path calls only the selected observations and is checked below.
"""
from ledger41 import *
from live41 import *
from newpanel import signals
from q4 import decisions4,raw4
def read_obs(t,tag):
    x=signals(t,tag);f=evaldir(t)/(tag+'_obs.npz')
    with np.load(f) as z:d=dict(z)
    if t==3:d['iq']=normalize(x[:,0])
    else:d['iq']=normalize(x)
    assert all(len(v)==len(x) for v in d.values())
    return x,d
def get_models(run,t,dev,prototype=False):
    m,th=get_sft(run,t,dev,allow_trial=prototype)
    others={} if prototype else {key:get_policy(key,m,t,dev) for key in pg_all(run)}
    return m,th,others
@torch.no_grad()
def apply(net,policies,t,d,batch,dev):
    rows=[]
    for i in range(0,len(d['iq']),batch):
        def get(k):return torch.as_tensor(d[k][i:i+batch],device=dev)
        out=all3(net,get('iq'),get('z')) if t==3 else all4(net,get('iq'),get('z0'),get('iq2'),get('z1'))
        for key,(m,_) in policies.items():out[key]=m(out['state'])
        out.pop('state',None)
        rows.append(npbatch(out))
    return concat_np(rows)
def check_live(t,tag,run,x,d,m,th,others,out,dev,batch):
    # A paired end-to-end check with a genuinely lazy observer, and a full
    # pass over all B210 rows for the primary runs. Preserve either result.
    full=(tag=='b210' and run in ['t%d_lora%d'%(t,seeds(t)[0]),'t%d_frozen%d'%(t,seeds(t)[0])])
    n=len(x) if full else min(32,len(x))
    y=Live.__new__(Live);y.dev=dev;y.net=m;y.task=t
    if t==3:y.physical=Measure(dev)
    results={}
    for k,(pol,rate) in [(run,(None,th))]+list(others.items()):
        y.rl=pol;y.th=rate
        if t==3:
            vals=out[k] if k!=run else out['values']
            g=vals[:n,:2]
            expected=np.where(g.max(1)>rate['threshold'],1+g.argmax(1),0)
            base=out['pred'][np.arange(n),expected]
            batches=[y.estimate(x[i:min(n,i+batch),0]) for i in range(0,n,batch)]
            acts=np.concatenate([r['action'] for r in batches]);live=np.concatenate([r['pred'] for r in batches])
            delta=abs(live-base)/SCALE
            result=dict(n=n,decisions_differ=int((acts!=expected).sum()),max_mad=delta.max(0).tolist(),
                        mean_mad=delta.mean(0).tolist(),extra=int((acts>0).sum()))
            if full:save(evaldir(t)/(k+'_live.npz'),action=acts,pred=live)
            if k==run:
                q=x[:min(8,n),0]
                no=y.estimate(q,price=1.e4)
                assert not np.any(no['action']) and np.array_equal(no['pred'],no['before'])
                assert not np.any(y.estimate(q,price=-1.e4)['action']==0)
                assert np.array_equal(no['pred'],y.estimate(q*8.,price=1.e4)['pred'])
                if x.shape[1]==4:
                    queries=[]
                    def get(ids):queries.extend(ids.tolist());return x[ids,1:]
                    stream=y.estimate(q,fetch=get,price=-1.e4)
                    assert sorted(queries)==np.flatnonzero(stream['action']==3).tolist()
                    assert (stream['extra_samples']==3072).sum()==len(queries)
        else:
            raw=list(raw4(out['flat'][:n]))
            if k!=run:raw[2]=out[k][:n,0]
            ref=decisions4(raw,d['cand'][:n],rate['threshold'])
            batches=[y.recovery(x[i:min(n,i+batch)]) for i in range(0,n,batch)]
            act=np.concatenate([q['action'] for q in batches]);fc=np.concatenate([q['fc'] for q in batches]);bw=np.concatenate([q['bw'] for q in batches])
            result=dict(n=n,decisions_differ=int((act!=ref['action']).sum()),carrier_differ=int((abs(fc-ref['fc'])>1.e-6).sum()),max_bw_delta=float(abs(bw-ref['bw']).max()),extra=int(act.sum()))
            if full:save(evaldir(t)/(k+'_live.npz'),action=act,fc=fc,bw=bw)
            if k==run:
                xx=x[:min(8,n)]
                no=y.recovery(xx,price=1.e4)
                assert not no['action'].any() and np.array_equal(no['fc'],no['initial_fc'])
                assert np.array_equal(no['bw'],y.recovery(xx*8.,price=1.e4)['bw'])
                assert y.recovery(xx,price=-1.e4)['action'].all()
        results[k]=result
    print('LIVE',t,tag,run,results)
    return results
def array_sha256(arr):
    a=np.ascontiguousarray(arr)
    h=hashlib.sha256(f'{a.dtype.str}:{a.shape}:'.encode('utf-8'))
    h.update(a.tobytes());return h.hexdigest()
def build_pred_provenance(run,t,tag,x,obs_path,seal):
    rt_dir=Path(os.environ.get('RUNTIME',str(R/'runtime')))
    opt=lambda p:sha(p) if p.is_file() else ''
    return dict(task=int(t),panel=str(tag),run=str(run),n_rows=int(len(x)),iq_shape=list(x.shape),
                iq_sha256=array_sha256(x),obs_sha256=sha(obs_path),run_weight_sha256=seal['models'][run]['hash'],
                policy_weight_hashes={k:seal['models'][k]['hash'] for k in pg_all(run)},
                encoder_sha256=opt(rt_dir/'encoder.pt'),grpo_sha256=opt(rt_dir/'grpo.pt'),net41_sha256=sha(R/'src/net41.py'))
def valid_cached_pred(path,prov_path,expected_prov,n_rows):
    if not (path.is_file() and prov_path.is_file()):return None
    saved=json.loads(prov_path.read_text(encoding='utf-8'))
    out_sha=saved.get('output_sha256','')
    core={k:v for k,v in saved.items() if k!='output_sha256'}
    if core!=expected_prov or not out_sha or sha(path)!=out_sha:return None
    out=dict(np.load(path,allow_pickle=False))
    return out if out and all(len(v)==n_rows for v in out.values()) else None
def predict(run,t,batch,dev,resume=False):
    assert run in runs(t)
    seal=check(t)
    for k in [run]+pg_all(run):assert seal['models'][k]['hash']==sha(W/k/'best.pt')
    init_seed(141)
    m,th,others=get_models(run,t,dev)
    folder=evaldir(t)
    print('START',run,t,dev,batch)
    logs={}
    for tag in E3 if t==3 else E4:
        x,d=read_obs(t,tag)
        obs_path=folder/(tag+'_obs.npz')
        path=folder/(run+'_'+tag+'.npz');prov_path=path.with_suffix('.provenance.json');tic=time.time()
        prov=build_pred_provenance(run,t,tag,x,obs_path,seal)
        out=valid_cached_pred(path,prov_path,prov,len(x)) if resume else None
        reused=out is not None
        if not reused:
            out=apply(m,others,t,d,batch,dev)
            save(path,**out)
            dump(prov_path,dict(prov,output_sha256=sha(path)))
        print(run,tag,len(x),round(time.time()-tic,2))
        logs[tag]=dict(n=len(x),hash=sha(path),iq_sha256=prov['iq_sha256'],reused=reused)
        if tag in ('b210','new%d'%t):
            logs[tag]['live']=check_live(t,tag,run,x,d,m,th,others,out,dev,batch)
        del x,d,out
    dump(folder/(run+'.json'),dict(seal=sha(dest(t)),panels=logs))
    print('COMMITTED',run)
def demo_check(run,t,dev):
    # Training-side integration test using tiny provisional checkpoints only.
    assert run in ('trial3','trial4d','t3_smallrf','t3_small','t4_small','t4_smallrf')
    m,th,_=get_models(run,t,dev,prototype=True)
    if t==3:
        x=np.load(V/'stage/iq/sim_dev.npy',mmap_mode='r')[:32]
        d=dict(iq=normalize(x[:,0]),z=Measure('cpu').full(x))
    else:
        from t4phy41 import build4
        x=np.load(V/'stage/t4/dev_input.npz')['iq'][:32]
        d=build4(x)
    out=apply(m,{},t,d,32,dev)
    r=check_live(t,'dev',run,x,d,m,th,{},out,dev,32)
    assert r[run]['decisions_differ']<=2
    dump(R/'tests'/('pilot_live_'+run+'.json'),r)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('run');p.add_argument('task',type=int,choices=[3,4])
    p.add_argument('--batch',type=int,default=48);p.add_argument('--demo',action='store_true');p.add_argument('--cpu',action='store_true')
    p.add_argument('--resume',action='store_true',help='Only reuse existing predictions when companion .provenance.json matches input I/Q and checkpoint SHA-256 digests')
    args=p.parse_args();dev=torch.device('cpu' if args.cpu else 'cuda:0')
    if args.demo:demo_check(args.run,args.task,dev)
    else:predict(args.run,args.task,args.batch,dev,resume=args.resume)
