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
n=len(q['tasks'])
tasks=np.asarray(q['tasks']);print('tasks',tasks.shape,tasks.dtype,str(tasks[:3])[:140])
if tasks.ndim==1 and tasks.dtype.kind in 'USi':
 names,inv,c=np.unique(tasks,return_inverse=True,return_counts=True)
 print([(str(n),int(x)) for n,x in zip(names[:15],c[:15])])
 np.save(dst/'types.npy',inv.ravel().astype('i2'))
 dump(dst/'types.json',dict(names=names.tolist(),counts=c.tolist(),hash=sha(dst/'types.npy')))
