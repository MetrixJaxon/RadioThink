"""Build T3 panels. Keep all windows from the same recording and parameter group together."""
import json, pathlib, hashlib, os, math, time, collections, csv
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import duckdb
R=pathlib.Path(__file__).resolve().parents[1]
V=pathlib.Path((R/'config/parent_dir.txt').read_text().strip())
U=V.parent.parent
B=V.parent/'usrp_b210_ota_20261215'
S=R/'stage';S.mkdir(exist_ok=True)
FNAME='task3_4_param_recovery_panel.npz'
def key(x):
    t=np.array(x,dtype='<f2',copy=True);t[t==0]=0
    return hashlib.sha256(t.tobytes()).digest()
def atomic(p,**arr):
    f=p.with_suffix('.part')
    with f.open('wb') as h:np.savez(h,**arr)
    f.replace(p)
def panel(z):
    return np.column_stack([z['cspb_eval_'+a] for a in ['sym_rate','snr_db','rolloff','cfo','rolloff_valid']]).astype('f4')
def main():
    truth=U/'CSPB.ML.2018R2/signal_record_C_2023.txt'
    assert hashlib.sha256(truth.read_bytes()).hexdigest()=='b87a57c7d9bbc1da3959439dc3b83924dcc188b83469d37b6c7a2508fe1d1e2a'
    labels={}; mod={}
    for ln in truth.read_text('ascii').splitlines():
        f=ln.split()
        if not f or not f[0].isdigit():continue
        sid=int(f[0]);m=f[1].lower();t,c,a,u,d,snr,_=map(float,f[2:9])
        labels[sid]=[(d/u if d else 1.)/t,snr,a if m!='msk' else 0.,c,int(m!='msk')]
        mod[sid]=m
    path=U/'RadioThink_Corpus_v2/manifests/increment_recordings_audited.parquet'
    db=duckdb.connect(':memory:');db.execute('set threads=4')
    records=db.execute(f"""select recording_id,split,split_group,storage_reference,byte_offset,sample_count
      from read_parquet('{path}') where dataset_id='cspb2018r2' order by storage_reference,byte_offset""").fetchall()
    sid=np.array([int(x[0].split('/')[-1]) for x in records])
    groups,g=np.unique([x[2] for x in records],return_inverse=True)
    train=np.array([x[1]=='train' for x in records])
    assert not set(g[train]).intersection(set(g[~train])) and len(set(sid))==len(sid)
    assert all(x[-1]==32768 and x[1] in ('train','validation') for x in records)
    n=len(records);y=np.asarray([labels[i] for i in sid],np.float32)
    seen=set()
    with (V/'cache/fovea_sft_trajectories.jsonl').open() as f:
        for ln in f:
            if 'T3_NEURAL_PARAMS' in ln:seen.add(json.loads(ln)['iq_idx_1'])
    pool=np.load(V/'cache/fovea_iq_pool.npy',mmap_mode='r')
    used={key(pool[i]) for i in seen}
    assert len(used)==24000
    print('reading',n,len(groups),len(used),flush=True)
    by=collections.defaultdict(list)
    for idx,rec in enumerate(records):by[rec[3]].append((idx,int(rec[4])))
    z=np.empty((n,4,2,1024),'f4');rms=np.empty(n,'f4')
    def read(job):
        filename,items=job
        assert str(filename).startswith(str(U/'RadioThink_TrainingStorage_v2/storage/cspb')+'/')
        with open(filename,'rb',buffering=0) as fp:
            for i,off in items:
                fp.seek(off+15872*8)
                v=np.frombuffer(fp.read(4*1024*8),'<c8').reshape(4,1024)
                amp=np.sqrt(np.mean(v.real.astype(float)**2+v.imag.astype(float)**2,1)).astype('f4')
                assert amp.min()>0 and np.isfinite(amp).all()
                rms[i]=amp[0]; xx=v/amp[:,None]
                z[i,:,0]=xx.real;z[i,:,1]=xx.imag
        return len(items)
    with ThreadPoolExecutor(7) as ex:print('read',sum(ex.map(read,by.items())),flush=True)
    keys=[key(a) for a in z[:,0]]
    assert len(keys)==len(set(keys))
    known=np.array([k in used for k in keys])
    assert int(known.sum())==24000 and not known[~train].any()
    unseen_g=sorted(set(g[train])-set(g[known]))
    assert len(unseen_g)>600
    rng=np.random.default_rng(4415);rng.shuffle(unseen_g)
    val=train & np.isin(g,unseen_g[:min(1024,len(unseen_g))])
    fit=train&~val
    assert not set(g[val])&set(g[fit]) and not known[val].any()
    old=np.load(V/'val_panels'/FNAME,allow_pickle=False)
    lookup={k:i for i,k in enumerate(keys)}
    arc=np.array([lookup[key(x)] for x in old['cspb_eval_iq']])
    assert (~train[arc]).all() and len(set(arc))==2400
    assert np.allclose(y[arc],panel(old),atol=1e-6)
    add=np.flatnonzero((~train)&(~np.isin(g,g[arc])))
    ds=dict(source_train=np.flatnonzero(fit),source_dev=np.flatnonzero(val),archive=arc,source_hold=add)
    report={'v3_t3_used':int(known.sum()),'train_group_count':len(set(g[train])),'source_test_groups':len(set(g[~train])),
            'validation_official_order':bool(np.allclose(z[arc,0],old['cspb_eval_iq'],atol=2e-6)),
            'new_window_offsets':[15872,16896,17920,18944],'source_hash_algorithm':'sha256(FP16 signed zero canonicalized)'}
    assert report['validation_official_order']
    for a,ia in ds.items():
        for b,ib in ds.items():
            if a!=b: assert set(g[ia]).isdisjoint(g[ib])
    kh={}
    for name,idx in ds.items():
        # Deliberately keep the v3 archive's first input and order identical.
        if name=='archive':z[idx,0]=old['cspb_eval_iq'];rms[idx]=old['cspb_eval_rms']
        kh[name]={key(x) for row in z[idx] for x in row}
        assert len(kh[name])==len(idx)*4
        assert name=='source_train' or not kh[name].intersection(used)
        report[name]=dict(n=len(idx),groups=len(set(g[idx])),v3_supervision=int(known[idx].sum()),extra_views=3)
        print(name,report[name],flush=True)
        atomic(S/(name+'.npz'),iq=z[idx],rms=rms[idx],y=y[idx],group=g[idx],sid=sid[idx],
               seen_v3=known[idx],mod=np.array([mod[t] for t in sid[idx]]))
    pp=B/'val_panels'/FNAME
    assert hashlib.sha256(pp.read_bytes()).hexdigest()==json.loads((B/'capture_manifest.json').read_text())['files_sha256'][FNAME]
    hw=np.load(pp,allow_pickle=False);hx=hw['cspb_eval_iq']
    kh['b210']={key(x) for x in hx}
    assert len(kh['b210'])==len(hx)==360 and not kh['b210']&used
    assert all(not kh[k]&kh[i] for k in kh for i in kh if i!=k)
    report['b210']=dict(n=len(hx),extra_views=0);report['overlap_across_partitions_all_views']=0
    atomic(S/'b210.npz',iq=hx[:,None],rms=hw['cspb_eval_rms'],y=panel(hw),sid=np.arange(len(hx)),group=np.arange(len(hx)))
    with (R/'artifacts/cspb_partition.csv').open('w') as f:
        w=csv.writer(f); w.writerow(['partition','sid','group','seen_v3','sha256'])
        for name,idx in ds.items():
            for i in idx:w.writerow((name,sid[i],groups[g[i]],int(known[i]),keys[i].hex()))
    report['truth_manifest_sha256']=hashlib.sha256(truth.read_bytes()).hexdigest()
    (R/'results/source_build.json').write_text(json.dumps(report,indent=2))
    print('COMMITTED',flush=True)
if __name__=='__main__':main()
