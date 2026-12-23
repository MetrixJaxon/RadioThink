"""Evaluation-only diagnostics using the original panel and reconstructed frame boundaries.
Do not import this file in an inference path. No new device or independent radio is implied.
"""
from pathlib import Path
import numpy as np,hashlib,json,csv
from score import summary,bootstrap,policy,paired
from frequency import recover,rho,BANDS
R=Path(__file__).resolve().parents[1];B=R/'guarded';D=B/'results'
FRAME=json.loads((R/'config/frame_map.json').read_text())
def groups(key):
    n=FRAME[key]
    return np.repeat(np.arange(len(n)),n)
def unit_score(y,q):
    s=summary(y,q)
    s['snr_mean_signed_error_db']=float((q[:,1]-y[:,1]).mean())
    a=q.copy()
    a[:,1]+=10*np.log10(1+np.clip(q[:,2],0,1))
    s['approx_esn0_mae_db']=float(abs(a[:,1]-y[:,1]).mean())
    s['approx_esn0_r2']=summary(y,a)['r2'][1]
    return s
def t3():
    z=R/'stage'
    y=np.load(z/'meta/b210.npz')['y']
    g=groups('h2a')
    original=np.load(z/'merged/raw_b210.npz')['qpred']
    neutral=np.load(z/'merged/b210.npz')['qpred']
    d=dict(np.load(B/'artifacts/predictions/fusion_b210.npz'))
    th=json.loads((B/'weights/policy_fusion/complete.json').read_text())['thresholds']['single']
    final,act,checked,raw,flags=policy(d,2,th['50'])
    n=len(y)
    assert n==len(g)==360
    old=dict(np.load(R/'artifacts/predictions/fusion_b210.npz'))
    prior=json.loads((R/'weights/policy_fusion/complete.json').read_text())['thresholds']['single']['50']
    v4a=policy(old,2,prior)[0]
    v={'raw_v3':original,'neutral_v3':neutral,'v4a':v4a,'v4b_initial':d['potential'][:,0],'v4b_unverified':raw,'v4b':final}
    live=B/'artifacts/live_t3_b210.npz'
    if live.is_file():v['v4b_live']=np.load(live)['pred']
    extra=R/'refined/results/b210_traces.csv'
    if extra.exists():
        rows=list(csv.DictReader(extra.open()))
        assert [int(row['id']) for row in rows]==list(range(n))
        v['spectral']=np.array([[row['final_'+k] for k in ('sym_rate','snr_db','rolloff','cfo_fine')] for row in rows],dtype='f4')
    out={k:unit_score(y,val) for k,val in v.items()}
    out['n_frames']=int(len(np.unique(g)))
    out['paired_ci95_within_capture_mae_reduction_vs_raw_v3']={k:bootstrap(y,original,q,g) for k,q in v.items() if k!='raw_v3'}
    out['paired_ci95_v4b_look']=bootstrap(y,v['v4b_initial'],v['v4b'],g)
    out['paired_ci95_v4b_verify']=bootstrap(y,raw,final,g)
    if 'spectral' in v:out['paired_ci95_spectral_reduction_vs_v4b']=bootstrap(y,final,v['spectral'],g)
    out['alpha_strata']={str(a):dict(n=int((y[:,2]==a).sum()),mae={k:float(abs(val[y[:,2]==a,2]-a).mean()) for k,val in v.items()}) for a in np.unique(y[:,2])}
    # Gain-only analysis never enters any model, scheduler, or threshold selection.
    out['frame_means']=[dict(batch=int(k),n=int((g==k).sum()),mae={j:summary(y[g==k],val[g==k])['mae'] for j,val in v.items()}) for k in np.unique(g)]
    return out
def ci(a,g):
    vals,ix=np.unique(g,return_inverse=True)
    rg=np.random.default_rng(443731)
    choice=rg.integers(0,len(vals),size=(4000,len(vals)))
    count=np.bincount(ix)
    b=np.bincount(ix,weights=a)
    avg=b[choice].sum(1)/count[choice].sum(1)
    return [float(k) for k in np.percentile(avg,[2.5,97.5])]
def t4():
    d=R/'stage/t4';p=R/'artifacts/predictions'
    x=np.load(d/'b210_input.npz')['iq'];y=np.load(d/'b210_targets.npz')
    g=groups('h2b');n=len(x)
    assert n==len(g)==360
    un=np.load(p/'t4_b210.npz');old=np.load(p/'t4_raw_b210.npz');guard=np.load(p/'guard_t4_b210.npz')
    fields=['fc_khz','fc_norm','bw_norm','rho64','rho1024']
    def evaluate(fc,bw):
        s=recover(x,fc,bw)
        e=abs(fc-y['fc'])
        return np.column_stack([e*y['fs']/1e3,e,abs(bw-y['bw']),rho(y['ref'],s,64),rho(y['ref'],s,1024)])
    a=un['raw_first'];b=un['raw_second']
    e={'raw_v3':evaluate(old['raw_first'][:,9],old['raw_second'][:,1]),
       'neutral_v3':evaluate(a[:,9],b[:,1]),'welch_first':evaluate(a[:,9],a[:,1]),
       'v4a':evaluate(un['fc'],un['bw']),'guard_only':evaluate(guard['fc'],a[:,1]),
       'v4b':evaluate(guard['fc'],guard['bw'])}
    assert np.allclose(e['v4b'][:,3:],guard['corr'],atol=1e-7)
    calls=guard['act'];adopted=guard['adopted']
    e['always_relook']=evaluate(guard['fc'],b[:,1])
    e['unverified']=evaluate(guard['fc'],np.where(calls,b[:,1],a[:,1]))
    with (D/'b210_recovery_traces.csv').open('w',newline='') as h:
        writer=csv.writer(h)
        writer.writerow(['id','frame','fs_hz','truth_fc_norm','truth_bw_norm','chosen_method','initial_fc','welch_fc','final_fc','initial_bw','proposed_bw_offline','final_bw',
                         'predicted_gain','second_called','second_adopted']+[m+'_'+k for m in e for k in fields])
        for i in range(n):
            writer.writerow([i,int(g[i]),y['fs'][i],y['fc'][i],y['bw'][i],BANDS[guard['method'][i]],a[i,0],a[i,9],guard['fc'][i],a[i,1],b[i,1],guard['bw'][i],
                un['query_value'][i],int(calls[i]),int(adopted[i]),*[v for k in e for v in e[k][i]]])
    out={k:dict(zip(fields,a.mean(0).tolist())) for k,a in e.items()}
    out.update(n_frames=int(len(np.unique(g))),n=int(n),second_calls=int(calls.sum()),adopted=int(adopted.sum()),
         v3_relook_requested=int(old['raw_first'][:,8].sum()),candidate_selection={k:int((guard['method']==j).sum()) for j,k in enumerate(BANDS)})
    for k in ('raw_v3','neutral_v3','guard_only','unverified'):
        u=(e['v4b']-e[k])*np.array([-1,-1,-1,1,1])
        out['gain_vs_'+k]={field:dict(mean=float(u[:,j].mean()),ci95=ci(u[:,j],g),better=int((u[:,j]>1e-7).sum()),worse=int((u[:,j]<-1e-7).sum())) for j,field in enumerate(fields)}
    out['fs_breakdown']={str(fs):dict(n=int((y['fs']==fs).sum()),**{k:dict(zip(fields,a[y['fs']==fs].mean(0).tolist())) for k,a in e.items()}) for fs in np.unique(y['fs'])}
    return out
def main():
    v=Path((R/'config/parent_dir.txt').read_text().strip())
    panel=v.parent/'usrp_b210_ota_20261215/val_panels/task3_4_param_recovery_panel.npz'
    assert hashlib.sha256(panel.read_bytes()).hexdigest()==FRAME['files'][panel.name]
    report=dict(provenance=FRAME,uncertainty='Exploratory. Bootstrap by reconstructed transmit batches within one fixed receiver campaign. No device-level interval. Improvements are positive.',t3=t3(),t4=t4())
    (D/'receiver_audit.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    print('T3',report['t3']['paired_ci95_v4b_look'])
    print('T4',report['t4']['gain_vs_raw_v3'])
    print('T4 second',report['t4']['gain_vs_guard_only']['rho1024'])
    print('PASS')
if __name__=='__main__':main()
