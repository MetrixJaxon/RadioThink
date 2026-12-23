"""The v3 frozen checkpoint as an unmodified posterior/representation provider."""
import socket, os, re, time, json, pathlib
import numpy as np
import torch
from f1_train_neural_fovea_v2_sft_20gpu import RadioThinkFoveaV2LLM
from f3_eval_complete_paper_suite import parse_llm_json_and_subbins, extract_subbin_param, format_phy_prompt
import fovea_v2_config as cfg
from fovea_v2_config import NODE_RUNTIME_MAP, phys_probs256_to_expectation
KEYS=['sym_rate','snr_db','rolloff','cfo_fine']
REQUEST='Estimate normalized symbol rate, fine CFO, rolloff factor, and in-band SNR using physical bin tokens.'
T4REQ='Estimate off-center carrier offset fc_norm and occupied bandwidth bw_norm, and trigger deterministic DSP recovery.'
R=pathlib.Path(__file__).resolve().parents[1]
def load_v3():
    rt=pathlib.Path(os.environ['RUNTIME'])
    assert (rt/'base/weights/merlin/pytorch_model.bin').is_file()
    NODE_RUNTIME_MAP[socket.gethostname().split('.')[0]]={'base':str(rt/'base'),'rt':str(rt/'env')}
    mdl=RadioThinkFoveaV2LLM(encoder_pt=rt/'encoder.pt',device=torch.device('cuda:0'),lora_r=32,lora_alpha=64.)
    assert mdl.encoder_sha256==cfg.FROZEN_FULL_ENCODER_SHA256
    sd=torch.load(rt/'grpo.pt',map_location='cpu',weights_only=True)
    assert set(sd)==set(mdl.trainable_state_dict().keys())
    mdl.load_trainable_state_dict(sd);del sd
    mdl.eval().requires_grad_(False)
    return mdl
@torch.inference_mode()
def first_pass(m,x,rms=None,with_text=False):
    """No reference labels, pilot schedule, class, device or origin are passed in."""
    x=np.ascontiguousarray(x,dtype='f4')
    n=len(x);assert x.shape==(n,2,1024)
    neutral=(rms is None)
    if neutral:rms=np.ones(n,'f4')
    cond=np.stack([np.zeros(n),np.zeros(n),np.full(n,32768.),rms],axis=1).astype('f4')
    prompts=[format_phy_prompt(0.,0,32768,float(r),REQUEST) for r in rms]
    hidden=[]
    def grab(module,args):
        if not hidden:hidden.append(args[0].detach().clone())
    hook=m.qwen.lm_head.register_forward_pre_hook(grab)
    try:
        texts,caps,traces,act=m.generate_foveated_closed_loop(torch.from_numpy(x).cuda(),torch.from_numpy(cond).cuda(),prompts,max_turn1_tokens=72,max_turn2_tokens=60)
    finally:hook.remove()
    p=np.zeros((n,4,256),'f4'); mu=np.zeros((n,4),'f4')
    ok=np.zeros((n,4),'i1');status=np.zeros((n,3),'i1')
    for i,(tx,c) in enumerate(zip(texts,caps)):
        js,valid,mp=parse_llm_json_and_subbins(tx,c)
        skip=str(js.get('rolloff','')).upper()=='NA'
        status[i]=[valid,skip,act[i]!='DIRECT_STOP']
        for k,key in enumerate(KEYS):
            if k==2 and skip: continue
            pos=k-int(k==3 and skip)
            cap=mp.get(key,c[pos] if pos<len(c) else None)
            if cap is not None:
                p[i,k]=cap[1];ok[i,k]=1
            mu[i,k]=extract_subbin_param(key,pos,mp,c)[0]
    h=hidden[0].cpu().numpy().astype('f2')
    assert h.shape==(n,2560) and np.isfinite(h).all() and np.isfinite(mu).all()
    out=dict(qpred=mu,qprob=p.astype('f2'),ok=ok,status=status,qhidden=h)
    if with_text:out['raw']=np.asarray(texts)
    return out
def run_smoke():
    t=time.time()
    m=load_v3();print('loaded',round(time.time()-t,2),flush=True)
    v=pathlib.Path(os.environ['RT_RUN_DIR'])
    with np.load(v/'val_panels/task3_4_param_recovery_panel.npz') as f:
        x=f['cspb_fit_iq'][:64]
    for n in [4,64]:
        t=time.time();o=first_pass(m,x[:n],with_text=True)
        print('smoke',n,round(time.time()-t,2),'sec',torch.cuda.max_memory_allocated()/2**30,'GiB',o['status'].sum(0),o['qpred'].mean(0),o['raw'][0],flush=True)
        assert o['status'][:,0].mean()>.9
    print('PASS')
if __name__=='__main__':run_smoke()
