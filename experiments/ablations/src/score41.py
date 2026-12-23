"""Batch-paired final scores. Predictions for all arms must be committed first."""
from ledger41 import *
from newpanel import signals
from metrics41 import *
import csv
def threshold(t):
    h={}
    for k in models41(t):
        rows=json.loads((W/k/'history.json').read_text())
        i=int(np.argmin([a['valid']['score']*(1 if t==3 else -1) for a in rows]))
        h[k]=rows[i]['valid']
    h['trees']=json.loads((W/'trees'/('dev%d.json'%t)).read_text())
    return h
def checks(t):
    check(t,True)
    root=evaldir(t)
    for k in runs(t):
        d=json.loads((root/(k+'.json')).read_text());assert d['seal']==sha(dest(t))
        for tag in (E3 if t==3 else E4):
            assert d['panels'][tag]['hash']==sha(root/(k+'_'+tag+'.npz'))
    assert json.loads((root/'replication.json').read_text())['label_hash']==sha(root/'new_targets.npz')
def target(t,tag):
    g=None
    if tag.startswith('new'):
        q=np.load(evaldir(t)/'new_targets.npz')
        if t==3:return q['y'],q['group'],q['regime']
        return (q['y'][:,0],q['y'][:,1],q['ref'],np.zeros(len(q['y']))),q['group'],q['regime']
    if tag=='b210':
        frame=json.loads((V/'config/frame_map.json').read_text())['h2a' if t==3 else 'h2b']
        g=np.repeat(np.arange(len(frame)),frame)
        assert len(g)==360
    if t==3:
        z=np.load(V/'stage/meta'/(tag+'.npz'))
        return z['y'],z['group'] if g is None else g,None
    q=np.load(V/'stage/t4'/(tag+'_targets.npz'))
    return (q['fc'],q['bw'],q['ref'],q['fs']),q['group'] if g is None else g,None
def pairs(t):
    result=[]
    for seed in seeds(t):
        d,f,e,h=['t%d_%s%d'%(t,b,seed) for b in ['lora','frozen','grpo','head']]
        result.extend([(d,f),(e,d),(e,f),(e,h),(h,d)])
        s=d.replace('_lora','_pair')
        result.extend([(s,e),(s,d),(s,h),(s,'v4')])
        for name in [d,e]:
            for u in ('t%d_smallrf'%t,'t%d_small'%t,'trees','v4','v3'):result.append((name,u))
            if t==3:result.append((name,'v4physics'))
    return result
def readouts(t,tag):
    root=evaldir(t)
    ctrl=dict(np.load(root/(tag+'_controls.npz')))
    d=dict(np.load(root/(tag+'_obs.npz')))
    runs_out={k:dict(np.load(root/(k+'_'+tag+'.npz'))) for k in runs(t)}
    return ctrl,d,runs_out
def task3(tag,ctrl,obs,outputs,th,stream):
    y,group,regime=target(3,tag)
    h=Board(3,group,lambda p:metric3(y,p),regime)
    k=3 if stream else 2
    price='stream_th' if stream else 'threshold'
    h.add('v3',ctrl['legacy'][:,None])
    for key,name in [('physics','v4physics'),('fusion','v4')]:
        pref=key+'_'
        h.add(name,ctrl[pref+('stream_pred' if stream else 'pred')],ctrl[pref+'values'][:,:k],ctrl[pref+'price'][int(stream)])
    h.add('trees',obs['z'][:,:k+1,:4],ctrl['trees'][:,:k],th['trees'][price])
    for r,c in outputs.items():
        p=c['pred'][:,:k+1]
        h.add(r,p,c['values'][:,:k],th[r][price])
        for pgname in pg_all(r):h.add(pgname,p,c[pgname][:,:k],th[pgname][price],like=r)
    return h,y
def task4(tag,ctrl,obs,outputs,th):
    (fc,bw,ref,fs),group,regime=target(4,tag)
    x=signals(4,tag)
    h=Board(4,group,lambda p:waveform4(x,ref,fc,bw,fs,p),regime)
    h.add('v3',np.column_stack([ctrl['legacy_fc'],ctrl['legacy_bw']])[:,None],legacy_paid=True)
    h.add('v3coarse',np.column_stack([ctrl['coarse_fc'],ctrl['coarse_bw']])[:,None])
    p=np.stack([np.column_stack([ctrl['fc'],ctrl[s]]) for s in ['b0','b1']],1)
    h.add('v4',p,ctrl['values'][:,None],float(ctrl['price']))
    r=raw4(ctrl['trees'])
    h.add('trees',potentials4(r,obs['cand']),r[2][:,None],th['trees']['threshold'])
    for run,c in outputs.items():
        r=raw4(c['flat']);p=potentials4(r,obs['cand'])
        h.add(run,p,r[2][:,None],th[run]['threshold'])
        for pgname in pg_all(run):h.add(pgname,p,c[pgname],th[pgname]['threshold'],like=run)
    return h,np.column_stack([fc,bw,fs])
def report_live(h,outdir):
    t=h.t;result={}
    for file in sorted(evaldir(t).glob('*_live.npz')):
        key=file.name[:-len('_live.npz')]
        assert key in h.act,key
        act=h.act[key]['operating']
        q=dict(np.load(file))
        pred=q['pred'] if t==3 else np.column_stack([q['fc'],q['bw']])
        result[key]=dict(**floats(t,avg(h.metric(pred))),calls=int((q['action']>0).sum()),action_drift=int((act!=q['action']).sum()),n=len(pred))
    dump(outdir/'live_b210.json',result)
def b210csv(h,y,path):
    fields=['sym_rate','snr_db','rolloff','cfo_fine','rolloff_valid'] if h.t==3 else ['fc','bw','fs']
    pred=fields[:4 if h.t==3 else 2]
    with path.open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['id','frame','model','action','priority']+['true_'+k for k in fields]+['pred_'+k for k in pred]+FIELDS[h.t])
        for i in h.ids:
            for k,v in h.act.items():
                a=v['operating'][i];p=h.preds[k][i,a]
                if k=='v3' and h.t==4:label='legacy_full'
                else:label=(ACTIONS if h.t==3 else ['stop','recenter'])[a]
                prior=h.recs.get(k+'_priority')
                # Preserve the exact binary32 values when independent readers parse
                # decimal text as binary64, including tiny carrier residuals.
                w.writerow([i,h.groups[i],k,label,float(prior[i]) if prior is not None else '',
                            *map(float,y[i]),*map(float,p),*map(float,h.chosen[k]['operating'][i])])
def score(t):
    checks(t)
    root=R/'results'/('t%d'%t);root.mkdir(exist_ok=True)
    th=threshold(t)
    dump(root/'thresholds.json',th)
    rows=[];comps=[]
    for tag in (E3 if t==3 else E4):
        ctrl,obs,models=readouts(t,tag)
        for stream in ([False,True] if t==3 and tag!='b210' else [False]):
            h,y=task3(tag,ctrl,obs,models,th,stream) if t==3 else task4(tag,ctrl,obs,models,th)
            key=tag+('_stream' if stream else '')
            res=h.summarize(pairs(t))
            if tag=='b210':
                report_live(h,root)
                b210csv(h,y,root/'b210.csv')
            dump(root/(key+'.json'),res)
            save(evaldir(t)/(key+'_paired.npz'),group=h.groups,target=y,**h.recs)
            for k,parts in res['models'].items():
                for mode,row in parts.items():
                    if mode=='force':continue
                    rows.append(dict(split=key,model=k,budget=mode,n=h.n,calls=row['calls'],rate=row['calls']/h.n,
                          **{fld:row[fld] for fld in FIELDS[t]}))
            for pair,r in res['paired'].items():
                for mode,p in r.items():
                    for name,s in p['effects'].items():comps.append(dict(split=key,pair=pair,budget=mode,field=name,**s))
            print(key,'n',len(y),'groups',h.paired.n,'primary 50',[(k,round(r['exact50'][FIELDS[t][0]],6)) for k,r in h.out.items() if 'exact50' in r])
    for n,data in [('scores',rows),('effects',comps)]:
        with (root/(n+'.csv')).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    dump(root/'verified.json',dict(seal=sha(dest(t)),files={k.name:sha(k) for k in root.iterdir() if k.is_file() and k.name!='verified.json'}))
    print('SCORED',t)
if __name__=='__main__':score(int(sys.argv[1]))
