"""Match historical text answers to the current held-out predictions by question and target. No API calls."""
from pathlib import Path
import sys,os,json,hashlib,re,csv
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here/'math'))
from score_functions import *
from score_functions import _extract_json
H=Path(os.getenv('RADIO_ARCHIVE','./workspace_data/RadioThink_Full_v1'))
R=Path(os.getenv('RADIO_CURRENT',str(here.parents[1])))
B=H/'usrp_b210_ota_20261215'
F=B/'results/frontier_api'
A=H/'ext_baselines_20261214/results'
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def rows(p):return [json.loads(l) for l in p.read_text(encoding='utf-8-sig').splitlines() if l.strip()]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def values(a):return [float(x) if np.isfinite(x) else None for x in a]
def as_json(p,obj):p.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,separators=(',',':')),encoding='utf-8')
families=['gpt_63_astra','claude_sonnet_55','gemini_4_flash','deepseek_v4_pro','qwen4_max']
names={f.name[4:-16]:read(f)['model'] for f in A.glob('AGI_*_v2_summary.json')}
assert set(families)<=set(names),names.keys()
metrics={3:['scaled_mae','symbol_mae','snr_mae_dB','rolloff_mae','cfo_mae','symbol_5pct'],4:['rho1024','rho64','fc_mae','bw_mae','fc_mae_kHz']}
res=dict(representatives=families,metrics=metrics)
summary=[]; detail=[];audit={}
def paired(u,v,g,seed):
    # Independent unit is a recorded group. Draw the same groups for both systems.
    gi,ii=np.unique(g,return_inverse=True)
    if len(gi)<2:return None
    sr=np.bincount(ii,weights=u-v);nr=np.bincount(ii)
    js=np.random.default_rng(seed).integers(len(gi),size=(5000,len(gi)))
    delta=sr[js].sum(1)/nr[js].sum(1)
    return values(np.quantile(delta,[.025,.975]))
for scope in ('archive','b210'):
    root=A if scope=='archive' else F
    panel=root/('agi_eval_panel_v2.jsonl' if root==A else 'b210_agi_panel_v2.jsonl')
    subset=root/'agi_bridge_subset.npz'
    q=rows(panel)
    sub=np.load(subset)
    res[scope]={}; audit[scope]={'panels':{x.name:sha(x) for x in [panel,subset]},'raw':{}}
    external={}
    for f in sorted(root.glob('agi_raw_*_v2.jsonl' if root==A else 'agi_raw_b210_*.jsonl')):
        key=f.stem[8:-3] if root==A else f.stem[13:]
        if key=='qwen3_4b':continue
        assert key in names,key
        data=rows(f);raw={r['qid']:r['raw'] for r in data}
        assert len(raw)==len(data) and len(raw)==len(q) and set(raw)=={r['qid'] for r in q}
        external[key]=raw
        audit[scope]['raw'][f.name]={'sha256':sha(f),'n':len(data)}
    for t,seeds,orig in [(3,(4103,4407),'T3A'),(4,(4231,4537),'T3B')]:
        sel=[r for r in q if r['task']==orig]
        if t==4:sel.sort(key=lambda x:x['sub_pos'])
        ids=[r['qid'] for r in sel]; i=np.array([r['ev_idx'] for r in sel])
        n=len(i); assert len(set(i))==n==(150 if root==A else 50)
        path=R/f'artifacts/eval{t}/{scope}_paired.npz'
        f=np.load(path);g=f['group'][i];y=f['target'][i]
        fields=['sym_rate','snr_db','rolloff','cfo_fine','rolloff_valid'] if t==3 else ['fc_norm','bw_norm','fs_hz']
        expect=np.array([[r['truth'][a] for a in fields] for r in sel])
        np.testing.assert_equal(y.astype(float),expect)
        if t==4:
            assert np.array_equal(i,sub['ev_idx'])
            for j,a in enumerate(['fc_true','bw_true','fs_hz']):np.testing.assert_allclose(sub[a],y[:,j],atol=1.e-8)
            prompt=np.array([list(map(float,re.search(r'fc_pass=([\d.+-]+); bw_10db=([.\d]+)',r['prompt']).groups())) for r in sel])
        def score(z):
            return metric3(y,z) if t==3 else metric4(sub['cor_iq'],sub['ref_iq'],y[:,0],y[:,1],y[:,2],z)
        def save_rows(key,seed,z,m):
            for j,x in enumerate(sel):
                detail.append([scope,'T'+str(t),key,seed,x['qid'],int(i[j]),str(g[j]),*z[j],*['']*(4-z.shape[1]),*values(m[j]),*['']*(6-m.shape[1])])
        def add(key,name,m,**details):
            av=values(avg(m))
            ci=paired(m[:,0],ref[:,0],g,1234+t) if key!='RadioThink' else None
            store[key]=dict(name=name,m=av,ci=ci,**details)
            summary.append([scope,'T'+str(t),key,name,n,len(np.unique(g)),*av,*['']*(6-m.shape[1]),*(ci or ['','']),details.get('echo',''),details.get('nonJSON',''),details.get('NA','')])
        store={}
        metric=[]; maxdiff=[]; actions=[]
        for seed in seeds:
            prefix=f't{t}_grpo{seed}_operating_'
            z=f[prefix+'pred'][i]
            m=score(z)
            diff=np.nanmax(abs(m-f[prefix+'metric'][i]),axis=0)
            maxdiff.append(values(diff))
            assert diff[0]<1e-5,diff
            metric.append(m);actions.append(int(np.count_nonzero(f[prefix+'act'][i])))
            save_rows('RadioThink',seed,z,m)
        ref=np.mean(metric,axis=0)
        add('RadioThink','RadioThink v4.1',ref,seeds=[values(avg(z)) for z in metric],calls=actions)
        pred={}
        for k,answers in external.items():
            raw=[answers[x] for x in ids]
            assert all(x.strip() for x in raw)
            z=np.array([(parse_t3a_response if t==3 else parse_t3b_response)(x) for x in raw])
            parsed=[_extract_json(x) for x in raw]
            flags={'nonJSON':sum(not ok for _,ok in parsed)}
            if t==3:flags.update(NA=sum(str(j.get('rolloff')).upper()=='NA' for j,_ in parsed))
            if t==4:flags.update(echo=int(np.all(z==prompt,axis=1).sum()),echoRaw=sum(list(_extract_json(x)[0].get(a) for a in fields[:2])==p.tolist() for x,p in zip(raw,prompt)))
            pred[k]=z
            m=score(z);save_rows(k,'cache',z,m);add(k,names[k],m,**flags)
        s=np.stack([pred[k] for k in families])
        agree=int(np.all(s==s[:1],axis=(0,2)).sum())
        res[scope][t]=dict(n=n,groups=len(np.unique(g)),agree=agree,allAgree=int(np.all(np.stack(list(pred.values()))==s[:1],axis=(0,2)).sum()),rolloffValid=int(y[:,4].sum()) if t==3 else None,rows=store)
        audit[scope][t]=dict(tag=orig,n=n,n_ids=len(set(ids)),label_max_diff=float(abs(expect-y).max()),recalculation_abs_max=maxdiff,predictions_hash=sha(path),ids=ids)
        print(scope,t,'agreement',agree,'groups',len(np.unique(g)),'recalc',np.max(np.array(maxdiff)[:,0]))
        for k in ['RadioThink']+families:print(k, np.round(store[k]['m'],5),store[k].get('echoRaw',''))
as_json(here/'matched.json',res)
as_json(here/'audit_match.json',audit)
for name,records,head in [('paired_external',detail,'panel task family seed qid ev_idx group pred1 pred2 pred3 pred4 m1 m2 m3 m4 m5 m6'),('external_summary',summary,'panel task family name n groups m1 m2 m3 m4 m5 m6 diff_low diff_high echo nonJSON rolloff_NA')]:
    with (here/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(head.split());w.writerows(records)
