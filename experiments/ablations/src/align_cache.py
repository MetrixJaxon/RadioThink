"""Prepare the inherited RadioBridge supervised trajectories as structured numpy arrays (no pickle at training time)."""
from defs41 import *
import zipfile,pickle,_codecs
class Limited(pickle.Unpickler):
    def find_class(self,m,n):
        table={('numpy.core.multiarray','_reconstruct'):np.core.multiarray._reconstruct,('numpy','ndarray'):np.ndarray,('numpy','dtype'):np.dtype,('_codecs','encode'):_codecs.encode,('numpy.core.multiarray','scalar'):np.core.multiarray.scalar}
        if (m,n) not in table:raise ValueError((m,n))
        return table[m,n]
P=Path(os.environ['RT_RUN_DIR'])
src=P/'cache'/'fovea_v3_sft_tokenized_81tok.pt';dst=A/'align'
dst.mkdir(exist_ok=True)
with zipfile.ZipFile(src) as z:
    name=z.namelist()[0];assert name.endswith('/data.pkl')
    with z.open(name) as f:q=Limited(f).load()
n=len(q['iq_idx_1']);assert n==486780
print('keys',list(q),n)
meta={}
for k in ['iq_idx_1','iq_idx_2','em1_rel','em2_rel','cond1','aug','seqs','sup_masks']:
    if k not in q:continue
    if k in ('seqs','sup_masks'):
        lens=np.array(list(map(len,q[k])),np.int32)
        if k=='seqs':
            offset=np.cumsum(np.r_[0,lens],dtype='i8')
            np.save(dst/'offset.npy',offset)
        else:assert np.array_equal(offset[1:]-offset[:-1],lens)
        a=np.concatenate(q[k]).astype('i4' if k=='seqs' else bool)
    else:a=np.asarray(q[k])
    print(k,a.shape,str(a.dtype),a.min() if a.dtype.kind in 'iuf' else '-',a.max() if a.dtype.kind in 'iuf' else '-')
    assert not a.dtype.hasobject
    np.save(dst/(k+'.npy'),a,allow_pickle=False)
    meta[k]=dict(shape=list(a.shape),hash=sha(dst/(k+'.npy')))
pool=np.load(P/'cache/fovea_iq_pool.npy',mmap_mode='r')
def fp(x):return hashlib.sha256(x.astype('f2').tobytes()).digest()
hashes=[fp(x) for x in pool]
d=np.load(P/'val_panels/task5_adjudication_panel.npz');h=d['role']==1
lab=d['label'][h];wave=[fp(x) for x in d['iq'][h]]
train_n=n//80*80;ids=np.random.default_rng(20261420).permutation(n)[:train_n]
z=np.int32(np.unique(np.r_[q['iq_idx_1'][ids],q['iq_idx_2'][ids][(q['iq_idx_2'][ids]>=0)&(q['em2_rel'][ids]>=0)]]))
assert z.min()>=0 and z.max()<len(pool)
used=set(hashes[i] for i in z)
hit=np.array([v in used for v in wave])
check=dict(rows=train_n,used_pool=len(z),unique_waveforms=len(used),hit=int(hit.sum()),total=len(wave),by_label=[dict(label=int(j),n=int((lab==j).sum()),hit=int(hit[lab==j].sum())) for j in np.unique(lab)])
print('Referenced T5',check)
dump(R/'tests/align_references.json',check)
dump(dst/'manifest.json',dict(n=n,cache=sha(src),data=meta,offset=sha(dst/'offset.npy'),original_used=check))
