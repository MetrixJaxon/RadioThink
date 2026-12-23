"""First-turn alignment design. Select one training answer per recorded waveform.
Supervised rows only, using identical neutral prompt and condition vector in all arms.
"""
from defs41 import *
import collections
src=A/'align'
P=Path(os.environ['RT_RUN_DIR'])
def get(k):return np.load(src/(k+'.npy'),mmap_mode='r')
def main():
    print('Validating supervised cache')
    with (src/'manifest.json').open() as f:meta=json.load(f)
    for k in ['iq_idx_1','seqs','sup_masks']:
        assert sha(src/(k+'.npy'))==meta['data'][k]['hash']
    meta_type=json.loads((src/'types.json').read_text())
    assert sha(src/'types.npy')==meta_type['hash']
    assert meta_type['names']==['T1_HIER_ABSTAIN','T1_HIER_CLEAN','T2_FOVEA_TIME','T34_FOVEA_SPEC','T3_NEURAL_PARAMS','T5_NEURAL_ADJUD']
    assert sha(src/'offset.npy')==meta['offset']
    o=get('offset');seq=get('seqs');sup=get('sup_masks')
    cat=get('types');ids=get('iq_idx_1')
    pool=np.load(P/'cache/fovea_iq_pool.npy',mmap_mode='r')
    seen=set();rows=[];which=[];occ=collections.Counter()
    digest=[hashlib.sha256(a.tobytes()).digest() for a in pool]
    rng=np.random.default_rng(705201)
    for j in rng.permutation(len(cat)):
        t={0:1,1:1,3:4,4:3}.get(int(cat[j]))
        if not t:continue
        fingerprint=digest[ids[j]]
        if fingerprint in seen:continue
        seen.add(fingerprint)
        ix=o[j];mask=sup[ix:o[j+1]]
        on=np.flatnonzero(mask)
        assert len(on)
        end=np.flatnonzero(~mask[on[0]:])
        n=int(end[0]) if len(end) else len(mask)-on[0]
        start=int(ix+on[0])
        assert n>=8 and n<=100,(t,n)
        y=seq[start:start+n]
        assert y[-1]==151645,(t,int(y[-1]))
        rows.append((j,t,ids[j],start,n))
        which.append(fingerprint)
        occ[t]+=1
    rows=np.asarray(rows,dtype='i8')
    info={}
    # A fixed global batch of 80. No padding via repeated examples.
    cut=len(rows)//80*80; sub=rows[:cut]
    for t in [1,3,4]:
        ix=sub[sub[:,1]==t]
        info[str(t)]=dict(n=int(len(ix)),max_answer=int(ix[:,4].max()),min_answer=int(ix[:,4].min()))
    np.save(src/'design.npy',sub,allow_pickle=False)
    plan=dict(created='2026-12-17',source='first turn of inherited multichannel training cache',
      pool_sha=sha(P/'cache/fovea_iq_pool.npy'),cache_sha=sha(src/'manifest.json'),rows_sha=sha(src/'design.npy'),
      input='neutral condition [0,0,32768,1], identical task text, 1024 samples, no receiver fields or second-turn hints',
      initial='same pretrained frozen RadioMind and dense Qwen; new randomized LoRA+projector+extension tokens, no downstream checkpoint',
      arms=['full','no_psd','no_cyc','no_spectra','feat_psd','feat_cyc','feat_both'],
      train_order_seed=705201,weight_seed=41041,global_batch=80,steps=cut//80,unique_input=len(rows),dropped_tail=len(rows)-cut,
      objective='one full pass, supervised first-turn target token cross-entropy, token-weighted accumulation. Use last checkpoint, no test selection.',
      tasks=info,eval=['T1 family and jointly identified order','T3 normalized MAE','T4 full-window rho1024'],
      note='Standalone training intervention on RadioBridge, not a trained two-pass v4 system. No comparisons to independent small models.')
    dump(R/'config/alignment_study.json',plan)
    print('DESIGN',len(rows),cut,info)
if __name__=='__main__':main()
