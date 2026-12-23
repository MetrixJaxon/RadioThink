"""Restore v3 and v4 policies on their own evidence and thresholds. No target labels."""
from newpanel import *
from live41 import *
from q4 import raw4,K
from t4phy41 import build4
from trees41 import predict3,predict4
from frequency import features as f4, load_t4,bw_features
from carrier_guard import CarrierGuard
from data import pack_views
from serve import pack_weights
from policy import estimate
from score import policy
from concurrent.futures import ProcessPoolExecutor
def old3(d,tag,model,v3):
    # Archived tensors are preferred for exact comparability to the v4 report.
    if tag!='new3':
        p=dict(np.load(B/'artifacts/predictions'/(model+'_'+tag+'.npz')))
        y=np.load(V/'refined/artifacts'/(model+'_'+tag+'.npz'))
        edge_out=[y['base'],y['cycle']]
    else:
        rd,ctrl,_=pack_weights(B/'weights',model,'cpu')
        edge=[models('physics' if model=='physics' else 'fusion',k,'cpu') for k in ['base','cycle']]
        rows=[]
        with torch.no_grad():
            for s in range(0,len(d),128):
                ix=slice(s,s+128)
                q={k:v[ix] for k,v in v3.items()}
                x=d[ix]
                views=at.views(x)
                inputs=torch.as_tensor(pack_views(views,q))
                raw=estimate(rd,inputs,range(4))
                adv=torch.stack([ctrl.gain(inputs,raw[:,0],raw[:,j],j) for j in [1,2,3]],1)
                part=dict(potential=raw,value=ctrl.values(inputs,raw[:,0]),adv=adv)
                for j in [0,1]:
                    a,b=evidence(x[:,0],raw[:,j].numpy(),raw[:,0].numpy(),j==1)
                    part['edge%d'%j]=average(edge[j],torch.from_numpy(a),torch.from_numpy(b))
                rows.append(npbatch(part))
        p=concat_np(rows)
        edge_out=[p['edge0'],p['edge1']]
    weight=json.loads((V/'refined/config/frozen.json').read_text())['weights'][model]
    th=json.loads((B/'weights'/('policy_'+model)/'complete.json').read_text())['thresholds']
    prefix=model+'_'
    # Use spectral enhancement for the single-window system; the v4 stream model
    # was trained and reported without it. Both are explicitly exported.
    post=policy(p,2,0.)[2]
    for j,name in enumerate(['base','cycle']):
        post[:,j]+=np.array(weight[name])*(edge_out[j]-post[:,j])
    output=dict(pred=post,values=p['value'],price=np.array([th['single']['50'],th['stream']['50']]))
    if d.shape[1]==4:output['stream_pred']=policy(p,3,0.)[2]
    return {prefix+k:v for k,v in output.items()}
def old4(x,tag):
    if tag!='new4':
        z=np.load(V/'artifacts/predictions'/('t4_'+tag+'.npz'))
        a=z['raw_first'];b=z['raw_second']
    else:
        r=np.load(evaldir(4)/'new_v3.npz')
        a=r['first'];b=r['second']
    v,c=zip(*[f4(x[i:i+128],a[i:i+128]) for i in range(0,len(x),128)])
    v,c=np.concatenate(v),np.concatenate(c)
    guard=CarrierGuard()
    j=guard.choose(v,c)
    fc=c[np.arange(len(x)),j]
    alg=load_t4()
    gain=alg['query'].predict(v)
    revise=alg['accept'].predict(bw_features(a,b,v))>0.
    th=json.loads((V/'weights/frequency/policy.json').read_text())['thresholds']['50']
    return dict(legacy_fc=a[:,9],legacy_bw=b[:,1],coarse_fc=a[:,0],coarse_bw=a[:,1],
          fc=fc,b0=a[:,1],b1=np.where(revise,b[:,1],a[:,1]),price=th,values=gain,accept=revise)
def merge_baseline(files,n):
    rows=[];cursor=0
    for path in files:
        with np.load(path,allow_pickle=False) as z:
            block=dict(z)
        ids=block.pop('ids')
        assert np.array_equal(ids,np.arange(cursor,min(cursor+64,n)))
        assert all(len(v)==len(ids) for v in block.values())
        rows.append(block);cursor+=len(ids)
    assert cursor==n
    return concat_np(rows)
def _arr_digest(arr):
    a=np.ascontiguousarray(arr)
    h=hashlib.sha256();h.update(f'{a.dtype.str}:{a.shape}:'.encode('utf-8'));h.update(a.tobytes())
    return h.hexdigest()
def newv3(t,rank=0,world=1,join=False,resume=False):
    check(t)
    assert 0<=rank<world and t in (3,4)
    from v3_bridge import load_v3,first_pass
    from t4_qwen import first,second
    x=signals(t,'new%d'%t)
    x_digest=_arr_digest(x)
    root=evaldir(t)/'v3_chunks';root.mkdir(exist_ok=True)
    def part(i):return root/('%06d.npz'%i)
    if join:
        y=merge_baseline([part(i) for i in range(0,len(x),64)],len(x))
        save(evaldir(t)/'new_v3.npz',**y)
        print('JOINED v3',t,len(x))
        return
    m=load_v3()
    for i in range(rank*64,len(x),64*world):
        p_i=part(i);prov_i=p_i.with_suffix('.provenance.json')
        prov=dict(task=int(t),offset=int(i),count=int(min(64,len(x)-i)),panel_sha256=x_digest)
        if resume and p_i.exists() and prov_i.exists() and json.loads(prov_i.read_text())==prov:continue
        batch=x[i:i+64].copy()
        if t==3:
            q=first_pass(m,batch[:,0])
            block={k:q[k] for k in ['qpred','qprob','qhidden','ok']}
        else:
            a,state=first(m,batch);b=second(m,state,np.arange(len(a)))
            block=dict(first=a,second=b)
        save(p_i,ids=np.arange(i,i+len(batch)),**block)
        dump(prov_i,prov)
        if (i//64//world)%4==0:print('v3',t,rank,i,len(x))
    print('DONE v3',t,rank)
    if world==1:newv3(t,join=True)
def init_cpu3():
    global measured
    torch.set_num_threads(1)
    measured=Measure('cpu')
def proc3(x):
    return measured.full(x)
def controls(t,resume=False):
    check(t)
    out=evaldir(t)
    if t==3:
        with ProcessPoolExecutor(10,initializer=init_cpu3) as pool:
            for tag in E3:
                target=out/(tag+'_obs.npz');prov_p=target.with_suffix('.provenance.json')
                x=signals(3,tag)
                prov=dict(task=3,panel=tag,n_rows=int(len(x)),iq_sha256=_arr_digest(x))
                if resume and target.is_file() and prov_p.is_file() and json.loads(prov_p.read_text())==prov:continue
                z=np.concatenate(list(pool.map(proc3,[np.array(x[i:i+128]) for i in range(0,len(x),128)])))
                assert z.shape==(len(x),4 if x.shape[1]==4 else 3,WIDTH)
                assert np.isfinite(z).all()
                f=out/'new_v3.npz' if tag=='new3' else V/'stage/merged'/(tag+'.npz')
                with np.load(f) as q:v3={k:q[k] for k in ['qpred','qprob','qhidden','ok']}
                y=dict(legacy=v3['qpred'],trees=predict3(z))
                for name in ['physics','fusion']:y.update(old3(x,tag,name,v3))
                save(out/(tag+'_controls.npz'),**y)
                save(target,z=z);dump(prov_p,prov)
                print('DONE T3',tag,len(x),sha(target))
    else:
        with ProcessPoolExecutor(12) as pool:
            for tag in E4:
                target=out/(tag+'_obs.npz');prov_p=target.with_suffix('.provenance.json')
                x=signals(4,tag)
                prov=dict(task=4,panel=tag,n_rows=int(len(x)),iq_sha256=_arr_digest(x))
                if resume and target.is_file() and prov_p.is_file() and json.loads(prov_p.read_text())==prov:continue
                d=concat_np(list(pool.map(build4,[np.array(x[i:i+64]) for i in range(0,len(x),64)])))
                assert len(x)==len(d['cand'])
                y=old4(x,tag)
                y['trees']=predict4(d['z0'],d['z1'])
                save(out/(tag+'_controls.npz'),**y)
                save(target,**{k:v for k,v in d.items() if k!='iq'});dump(prov_p,prov)
                print('DONE T4',tag,len(x),sha(target))
    print('COMMITTED')
if __name__=='__main__':
    res_flag='--resume' in sys.argv
    argv=[a for a in sys.argv if a!='--resume']
    if argv[1]=='newv3':newv3(*map(int,argv[2:]),resume=res_flag)
    elif argv[1]=='join':newv3(int(argv[2]),join=True)
    elif argv[1]=='cpu':controls(int(argv[2]),resume=res_flag)
    else:raise ValueError(argv[1])
