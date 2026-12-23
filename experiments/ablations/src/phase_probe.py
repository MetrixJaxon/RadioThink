"""Post hoc T1 channel diagnosis. No optimization, no test target access."""
from bridge_eval import *
import sys
MECH=R/'config/phase_probe.json'
design=json.loads(MECH.read_text())
def ablate(vals,arm):
    f,g,c,h=(v.clone() for v in vals)
    assert (tuple(c.shape[1:]),h.shape[1])==((1,512),998)
    if arm in ('drop_phase','drop_both'):h[:,896:992]=0
    if arm in ('drop_envelope','drop_both'):
        h[:,:768]=0;c.zero_()
    return f,g,c,h

def probe(arms):
    dev=torch.device('cuda:0')
    w=W/(ALIGN_PREFIX+'full')
    primary=R/'result'/ALIGN_EVAL/'full'
    hw=sha(w/'final.pt')
    assert hw==json.loads((w/'done.json').read_text())['sha256']
    assert hw==json.loads((primary/'done.json').read_text())['weight']
    model=model_for(dev,'full')
    checkpoint=torch.load(w/'final.pt',map_location='cpu',weights_only=True)
    assert checkpoint['plan']==sha(PLAN) and checkpoint['arm']=='full'
    assert set(checkpoint['model'])==set(k for k,p in model.named_parameters() if p.requires_grad)
    model.load_trainable_state_dict(checkpoint['model']);del checkpoint
    model.requires_grad_(False).eval()
    assert not any(p.requires_grad for p in model.parameters())
    original=model.projector._compute_disentangled_unitary_tensors
    for arm in arms:
        assert arm in design['arms']
        d=R/'result'/f'phase_{REPEAT}'/arm
        d.mkdir(exist_ok=True,parents=True)
        if (d/'done.json').exists():
            assert json.loads((d/'done.json').read_text())['weight']==hw
            continue
        stats={}
        def wrap(*args,**kwargs):
            val=original(*args,**kwargs)
            out=ablate(val,arm)
            if not stats:
                assert torch.equal(val[0],out[0]) and torch.equal(val[1],out[1])
                for k,lo,hi in [('envelope',0,768),('psd',768,896),('phase',896,992),('scalars',992,998)]:
                    src=val[3][:,lo:hi];dst=out[3][:,lo:hi]
                    blank=(arm=='drop_'+k or arm=='drop_both' and k in ('phase','envelope'))
                    assert torch.count_nonzero(src).item()>0
                    if blank:assert torch.count_nonzero(dst).item()==0
                    else:assert torch.equal(src,dst)
                    stats[k]=int(blank)
                if stats['envelope']:
                    assert torch.count_nonzero(out[2]).item()==0
                else:assert torch.equal(val[2],out[2])
                print('VERIFIED',arm,stats,flush=True)
            return out
        model.projector._compute_disentangled_unitary_tensors=wrap
        eval_panel(model,argparse.Namespace(batch=64,arm=arm),1,dev,d)
        assert len(stats)==4
        meta=dict(seed=DS['weight_seed'],weight=hw,arm=arm,trainable=0,batch=64,changes=stats,source=sha(Path(__file__)),
            decoder=sha(R/'src/bridge_eval.py'),protocol=sha(MECH),data=sha(d/'eval1.npz'))
        if arm=='full':
            a=np.load(d/'eval1.npz');b=np.load(primary/'eval1.npz')
            meta['equal_fields']=int((a['prediction']==b['prediction']).all(1).sum())
            meta['equal_text']=int((a['text']==b['text']).sum())
            print('REPLAY',meta['equal_fields'],meta['equal_text'],flush=True)
        dump(d/'done.json',meta);print('COMPLETE',arm,flush=True)
if __name__=='__main__':probe(sys.argv[1:])
