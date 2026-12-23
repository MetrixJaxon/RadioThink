"""Split the v3 wideband call into a cheap first turn and an optional second turn.
Inputs contain only IQ and, for legacy replay only, original metadata.
"""
from pathlib import Path
import os,json,time,socket,sys
import numpy as np
import torch
from v3_bridge import R,load_v3,T4REQ,format_phy_prompt,parse_llm_json_and_subbins,extract_subbin_param
from fovea_v2_config import refine_fc_in_band,apply_group_derotation_filter,phys_probs256_to_expectation
D=R/'stage/t4'
def parse1(m,s,c):
    v=m._extract_turn1_self_fovea_params(s,c,use_sampled_bin=False)
    extras=[]
    for k in range(2):
        if k>=len(c):extras+=[0.,1.,1.];continue
        p=c[k][1].astype(float)
        grid=np.linspace(0.,.5,256)
        st=np.sqrt(np.sum(p*(grid-np.sum(p*grid))**2))
        extras.extend([p.max(),st,-np.sum(p*np.log(p+1.e-12))])
    f=phys_probs256_to_expectation(c[0][1],'fc_norm') if c else v[0]
    b=phys_probs256_to_expectation(c[1][1],'bw_norm') if len(c)>1 else v[1]
    return [np.clip(f,-.25,.25),np.clip(b,.03,.46),*extras,float('<FOVEATE_SPEC>' in s)]
@torch.inference_mode()
def first(m,x,cond=None):
    n=len(x)
    if cond is None:cond=np.tile(np.array([0.,0.,32768.,1.],dtype='f4'),(n,1))
    prompts=[format_phy_prompt(float(v[0]),int(v[1]),int(v[2]),float(v[3]),T4REQ) for v in cond]
    p=[m.build_prompt1_ids(t) for t in prompts]
    h=[len(m.hdr_before_iq)]*n
    c=torch.as_tensor(cond,dtype=torch.float32,device='cuda')
    z=m.encode_rf_soft_tokens(torch.as_tensor(x,dtype=torch.float32,device='cuda'),c)
    text,tokens,caps=m._generate_from_prefix_seqs(p,h,z,max_new_tokens=72,do_sample=False)
    values=np.array([parse1(m,s,cap) for s,cap in zip(text,caps)])
    q0=np.array([m._extract_turn1_self_fovea_params(s,cap,use_sampled_bin=False) for s,cap in zip(text,caps)])
    fc=np.array([refine_fc_in_band(x[i],*v) for i,v in enumerate(q0)])
    return np.column_stack([values,fc]),(p,tokens,c,z,x,q0,fc)
@torch.inference_mode()
def second(m,state,ids):
    if not len(ids):return np.zeros((0,2))
    p,toks,cond,z,x,q0,fc=state
    prefix=[];cols=[];em1=[]
    obs,em2=m.build_obs_ids('[FOVEA_SPEC] <IQ_START><IQ_2_SLOT><IQ_END>')
    for k in ids:
        header=p[k]+toks[k]+[m.im_end_id]
        prefix.append(header+obs);cols.append(len(header)+em2);em1.append(len(m.hdr_before_iq))
    new=apply_group_derotation_filter(x[ids],fc[ids],q0[ids,1])
    idx=torch.as_tensor(ids,dtype=torch.long,device='cuda')
    z2=m.encode_rf_soft_tokens(torch.as_tensor(new,dtype=torch.float32,device='cuda'),cond[idx])
    texts,_,caps=m._generate_from_prefix_seqs(prefix,em1,z[idx],em2_rels=cols,z_rf2_opt=z2,has_iq2_mask=torch.ones(len(ids),dtype=torch.bool,device='cuda'),max_new_tokens=60,do_sample=False)
    out=[]
    for tx,c in zip(texts,caps):
        _,_,mp=parse_llm_json_and_subbins(tx,c)
        cf=extract_subbin_param('fc_norm',0,mp,c)[0];bw=extract_subbin_param('bw_norm',1,mp,c)[0]
        out.append([np.clip(cf,-.25,.25),np.clip(bw,.03,.46)])
    return np.asarray(out)
def run(rank,world):
    # Each record scored on both branches for the counterfactual training targets.
    assert (R/'results/t4_build.json').exists()
    dest=D/'q';dest.mkdir(exist_ok=True)
    n=0;start=time.time();m=load_v3()
    print('READY',socket.gethostname(),rank)
    tasks=[]
    for tag in ('raw_b210','raw_archive','b210','archive','hold','dev','train'):
        name=tag.replace('raw_','')
        z=np.load(D/(name+'_input.npz'))
        for i in range(0,len(z['cond']),64):
            tasks.append((tag,i))
    for tag,i in tasks[rank::world]:
        out=dest/('%s_%06d.npz'%(tag,i))
        if out.exists():continue
        name=tag.replace('raw_','')
        with np.load(D/(name+'_input.npz')) as z:
            if 'last' not in locals() or last!=name:
                xi=z['iq'];ci=z['cond'];last=name
        x=xi[i:i+64]
        cond=ci[i:i+64] if tag.startswith('raw_') else None
        aa,state=first(m,x,cond)
        bb=second(m,state,np.arange(len(x)))
        assert np.isfinite(aa).all() and np.isfinite(bb).all()
        with out.with_suffix('.part').open('wb') as f:np.savez(f,first=aa,second=bb)
        out.with_suffix('.part').replace(out)
        n+=len(x)
        print(rank,tag,i,len(x),n,round(time.time()-start,1),flush=True)
    print('DONE',rank,n)
if __name__=='__main__':run(int(sys.argv[1]),int(sys.argv[2]))

