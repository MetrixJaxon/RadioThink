"""Locked task prompts, neutral conditions, first-turn generation only.
Only raw IQ and pre-approved indices reach the decoder. Score in a second process.
"""
from context_fit import *
from serve import normalize
import re
def units(text,cap,t):
    try:
        j=json.loads(text[text.index('{'):text.rindex('}')+1])
        if not isinstance(j,dict):j={}
    except Exception:j={}
    if t==1:
        try:order=int(j.get('order',-1))
        except Exception:order=-1
        def code(v,grid):return grid.index(v) if v in grid else -1
        s=code(j.get('scheme'),cfg.SCHEME_NAMES)
        f=code(j.get('family'),cfg.FAMILY_NAMES)
        return [s,f,order,int(bool(j))],[],[]
    names=['sym_rate','snr_db','rolloff','cfo_fine'] if t==3 else ['fc_norm','bw_norm']
    na=t==3 and str(j.get('rolloff','')).upper()=='NA'
    result=[];discrete=[];bins=[]
    for ix,k in enumerate(names):
        if ix==2 and na:
            result.append(0.);discrete.append(0.);bins.append(-1)
            continue
        # Responses normally follow the training field order. A malformed prediction uses the fixed midpoint.
        pos=ix-int(na and ix==3)
        if pos<len(cap):
            raw=cap[pos]
            result.append(float(cfg.phys_probs256_to_expectation(raw[1],k)))
            discrete.append(float(cfg.phys_bin_idx_to_value(raw[0],k)))
            bins.append(raw[0])
        else:
            lo,hi=cfg.PHYS_PARAM_RANGES[k]
            result.append(.5*(hi+lo));discrete.append(.5*(hi+lo));bins.append(-1)
    valid=len(cap)==len(names)-int(na)
    return result+[int(valid),int(na)],discrete,bins
def iq_panel(t):
    valid=np.load(R/'tests/align_valid.npz')['t%d'%t]
    root=Path(os.environ['RT_RUN_DIR'])/'val_panels'
    if t==1:
        z=np.load(root/'task1_hierarchy_panel.npz')
        idx=np.flatnonzero(z['role']==1)[valid]
        src=z['iq'][idx]
    elif t in (3,4):
        z=np.load(root/'task3_4_param_recovery_panel.npz')
        src=z['cspb_eval_iq' if t==3 else 'bridge_eval_cor_iq'][valid]
    elif t==30:src=np.load(V/'stage/iq/b210.npy',mmap_mode='r')[valid,0]
    elif t==40:src=np.load(V/'stage/t4/b210_input.npz')['iq'][valid]
    return normalize(src)
@torch.inference_mode()
def eval_panel(m,args,task,dev,d):
    x=iq_panel(task);t=task//10 if task>=10 else task
    y=[];p=[];b=[];transcripts=[]
    prefix=m.build_prompt1_ids(prefix_text(t));start=time.time()
    for ix in range(0,len(x),args.batch):
        z=torch.as_tensor(x[ix:ix+args.batch],device=dev)
        rf=m.encode_rf_soft_tokens(z,conditions(z))
        assert torch.count_nonzero(rf[:,:65])==0
        assert bool(torch.count_nonzero(rf[:,65:]))==(args.arm!='no_rf')
        text,ids,cap=m._generate_from_prefix_seqs([prefix]*len(z),[len(m.hdr_before_iq)]*len(z),rf,max_new_tokens=64,do_sample=False)
        for row,cache in zip(text,cap):
            val,hard,idx=units(row,cache,t)
            y.append(val);p.append(hard);b.append(idx)
            transcripts.append(row)
        if ix==0 or ix%(args.batch*15)==0:print('generate',args.arm,task,ix+len(z),len(x),round(time.time()-start,2),flush=True)
    assert len(y)==len(x) and np.isfinite(y).all()
    save(d/f'eval{task}.npz',prediction=np.array(y),hard=np.array(p),bins=np.array(b),text=np.array(transcripts))
    print('predicted',task,len(x),round(time.time()-start,2))
def main(args):
    w=W/(ALIGN_PREFIX+args.arm)
    h=sha(w/'final.pt');assert h==json.loads((w/'done.json').read_text())['sha256']
    dev=torch.device('cuda:0')
    m=model_for(dev,args.arm)
    z=torch.load(w/'final.pt',map_location='cpu',weights_only=True)
    assert z['arm']==args.arm and z['plan']==sha(PLAN)
    assert set(z['model'])==set(k for k,p in m.named_parameters() if p.requires_grad)
    m.load_trainable_state_dict(z['model']);del z
    m.requires_grad_(False).eval()
    d=R/'result'/ALIGN_EVAL/args.arm;d.mkdir(exist_ok=True,parents=True)
    assert not (d/'done.json').is_file()
    meta=dict(weight=h,source=sha(Path(__file__)),arm=args.arm,seed=DS['weight_seed'],plan=sha(PLAN),panels={},batch=args.batch)
    for t in [3,4,30,40,1]:
        eval_panel(m,args,t,dev,d)
        meta['panels'][str(t)]=sha(d/f'eval{t}.npz')
    dump(d/'done.json',meta);print('COMPLETE',args.arm,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('arm');p.add_argument('--batch',type=int,default=64)
    main(p.parse_args())
