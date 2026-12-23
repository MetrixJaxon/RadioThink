"""Offline replay of spectral verification. Raw labels are used only in summarize()."""
from edge_data import F,B,R
from edge_net import models,BRANCH,evidence,average
from edge_live import approx_esn0
from score import summary,policy,bootstrap,paired,same_mix
import numpy as np
import torch,hashlib,json,sys,time,csv
from pathlib import Path
TAGS=('archive','source_hold','sim_hold','stress_hold','b210','challenge')
def state(tag,mode):
    if tag.startswith('challenge'):
        root=R/tag
        x=np.load(root/'stage/t3.npy',mmap_mode='r')
        q=[]
        for f in sorted((root/'artifacts').glob('t3_*.npz')):
            with np.load(f) as d:q.append({k[len(mode):]:d[k] for k in d.files if k.startswith(mode)})
        a={k:np.concatenate([e[k] for e in q]) for k in q[0]}
    else:
        x=np.load(R/'stage/iq'/(tag+'.npy'),mmap_mode='r')
        a=dict(np.load(B/'artifacts/predictions'/(mode+'_'+tag+'.npz')))
    assert len(x)==len(a['potential'])
    return x,a
def thresholds(mode):
    return json.loads((B/'weights'/('policy_'+mode)/'complete.json').read_text())['thresholds']['single']
def filename(tag,mode):return F/'artifacts'/(mode+'_'+tag+'.npz')
@torch.inference_mode()
def compute(tag,mode):
    start=time.time()
    assert (F/'config/frozen.json').is_file()
    x,d=state(tag,mode)
    nets={k:models(mode,k,'cuda:0') for k in BRANCH}
    result={k:[] for k in BRANCH}
    for i in range(0,len(x),128):
        s=slice(i,i+128)
        for a in (0,1):
            p,b=evidence(x[s,0],d['potential'][s,a],d['potential'][s,0],a==1)
            feat=torch.as_tensor(p,device='cuda');aux=torch.as_tensor(b,device='cuda')
            for key in (('base',) if a==0 else BRANCH[1:]):
                result[key].append(average(nets[key],feat,aux).cpu().numpy())
    out={k:np.concatenate(u) for k,u in result.items()}
    assert all(np.isfinite(v).all() and len(v)==len(x) for v in out.values())
    f=filename(tag,mode)
    with f.with_suffix('.tmp').open('wb') as h:np.savez_compressed(h,**out)
    f.with_suffix('.tmp').replace(f)
    print('DONE',tag,mode,len(x),round(time.time()-start,2))
def summarize(tag,mode):
    x,d=state(tag,mode)
    coef=json.loads((F/'config/frozen.json').read_text())['weights'][mode]
    with np.load(filename(tag,mode)) as u:pred=dict(u)
    ypath=R/tag/'stage/y3.npz' if tag.startswith('challenge') else R/'stage/meta'/(tag+'.npz')
    with np.load(ypath) as q:y=q['y'];group=q['group']
    th=thresholds(mode)
    ans=dict(n=len(y),rolloff_valid=int(y[:,4].sum()),budget={},ablations={})
    for pct in ('0','25','50','75','100'):
        before,a,z,raw,flags=policy(d,2,th[pct])
        v=z.copy()
        for j,name in enumerate(('base','cycle')):
            v[:,j]+=np.asarray(coef[name])*(pred[name]-v[:,j])
        idx=np.arange(len(x))
        final=v[idx,a]
        counts=np.bincount(a,minlength=3)
        ans['budget'][pct]=dict(**summary(y,final),counts=counts.tolist(),random_matched_mae=same_mix(y,v,counts))
        if pct!='50':continue
        ans.update(before_spectral=summary(y,before),compared_with_before=paired(y,before,final),
              compared_with_initial=paired(y,v[:,0],final),fixed_base=summary(y,v[:,0]),fixed_cycle=summary(y,v[:,1]))
        if tag!='b210':
            ans['ci95_gain_vs_before']=bootstrap(y,before,final,group)
            ans['ci95_gain_vs_initial']=bootstrap(y,v[:,0],final,group)
        else:
            es=final.copy();es[:,1]=approx_esn0(es)
            ans['supplementary_esn0']=summary(y,es)
        for alt in BRANCH[1:]:
            ab=v.copy()
            ab[:,1]=z[:,1]+np.array(coef[alt])*(pred[alt]-z[:,1])
            ans['ablations'][alt]=dict(blended=summary(y,ab[idx,a]),always_propose=summary(y,pred[alt]),
                force_selected_only=summary(y,np.where((a==1)[:,None],pred[alt],v[:,0])))
        if mode=='fusion':
            with (F/'results'/(tag+'_traces.csv')).open('w',newline='') as f:
                writer=csv.writer(f)
                writer.writerow(['id','action','rolloff_valid']+[k+'_'+field for k in ('truth','before','first','final') for field in ('sym_rate','snr_db','rolloff','cfo_fine')]+['approx_esn0_db'])
                es=approx_esn0(final)
                for i,j in enumerate(a):writer.writerow([i,['stop','cycle','calibrate'][j],y[i,4],*y[i,:4],*before[i],*v[i,0],*final[i],es[i]])
    return ans
def run():
    args=sys.argv[1:]
    if args[0]=='predict':
        _,tag,mode=args;compute(tag,mode)
    elif args[0]=='score':
        tags=args[1:] or TAGS
        assert all(filename(t,m).is_file() for t in tags for m in ('fusion','physics'))
        out={}
        for t in tags:
            out[t]={m:summarize(t,m) for m in ('fusion','physics')}
            print(t,out[t]['fusion']['budget']['50'])
        dest='metrics.json' if not args[1:] else ('-'.join(tags)+'_metrics.json')
        (F/'results'/dest).write_text(json.dumps(out,indent=2,allow_nan=False))
        print('COMMITTED')
    else:raise ValueError(args)
if __name__=='__main__':run()
