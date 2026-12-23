"""RadioThink v4.1 inference. One action at most. No labels or receiver metadata."""
from pathlib import Path
import sys,os,json,argparse
ROOT=Path(__file__).resolve().parent
def setup():
    paths=[ROOT/'upstream/v4',ROOT.parent/'RadioThink_v4',ROOT.parent/'radiothink_v4_20261217T0458Z']
    if os.environ.get('RT4'):paths.insert(0,Path(os.environ['RT4']))
    for v in paths:
        if (v/'src/edge_net.py').is_file():break
    else:raise FileNotFoundError('Point RT4 at the v4 directory')
    os.environ['RT4']=str(v)
    sys.path[:0]=[str(ROOT/'src'),str(v/'src'),str(v/'legacy')]
    os.environ.setdefault('OMP_NUM_THREADS','1')
    os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
    os.environ.setdefault('MKL_NUM_THREADS','1')
    return v
def options():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('task',choices=['estimate','stream','recover'])
    ap.add_argument('iq',type=Path,help='NumPy array of real I/Q channels')
    ap.add_argument('out',type=Path,help='New .npz output')
    ap.add_argument('--model',choices=['sft','grpo','frozen','head','pair','small','smallrf'],default='sft')
    ap.add_argument('--replicate',action='store_true',help='Use the second predetermined seed')
    ap.add_argument('--budget',choices=['dev','never','always'],default='dev')
    ap.add_argument('--cpu',action='store_true',help='For --model small only')
    ap.add_argument('--batch',type=int,default=32)
    arg=ap.parse_args()
    if arg.batch<1:ap.error('Batch must be positive')
    if arg.cpu and arg.model!='small':ap.error('CPU inference is for --model small')
    if arg.replicate and arg.model in ['small','smallrf']:ap.error('One seed for the small controls')
    if arg.out.suffix.lower()!='.npz' or arg.out.exists():ap.error('Choose a new .npz path')
    if not arg.out.parent.is_dir():ap.error('The output directory does not exist')
    return arg
def run(a):
    v=setup()
    import numpy as np
    from live41 import Live,sha
    t=4 if a.task=='recover' else 3
    stream=a.task=='stream'
    plan=json.loads((ROOT/'config/analysis.json').read_text(encoding='utf-8'))
    seed=plan['replicate' if a.replicate else 'primary'][str(t)]
    prefix='t%d_'%t
    kind=a.model
    policy=None
    if kind in ('head','grpo','pair'):
        policy=prefix+kind+str(seed);kind='sft'
    name=prefix+('lora' if kind=='sft' else kind)+('' if kind.startswith('small') else str(seed))
    doc=ROOT/('config/sealed%d.json'%t)
    if doc.exists():
        lock=json.loads(doc.read_text(encoding='utf-8'))
        for k in (name,policy):
            if k:assert sha(ROOT/'weights'/k/'best.pt')==lock['models'][k]['hash']
        for fname,h in lock['files'].items():
            if fname.startswith('src/') and (ROOT/fname).exists():assert sha(ROOT/fname)==h,fname
        for fname,h in lock['parents'].items():
            if fname.startswith(('src/','legacy/')) and (v/fname).exists():assert sha(v/fname)==h,fname
    elif kind!='small':raise RuntimeError('Run only sealed Qwen checkpoints')
    rows=np.load(a.iq,mmap_mode='r',allow_pickle=False)
    shape=(4,2,1024) if stream else (2,1024)
    if rows.shape[1:]!=shape or not len(rows) or rows.dtype.kind!='f':raise ValueError(f'Expected real float I/Q with shape [N,{shape}]')
    model=Live(t,name,policy,'cpu' if a.cpu else 'cuda:0')
    price={'dev':None,'always':-1.e4,'never':1.e4}[a.budget]
    data=[]
    for i in range(0,len(rows),a.batch):
        x=rows[i:i+a.batch]
        if t==4:d=model.recovery(x,price=price)
        elif stream:d=model.estimate(x[:,0],lambda ids:x[ids,1:],price)
        else:d=model.estimate(x,price=price)
        data.append(d)
    out={k:np.concatenate([row[k] for row in data]) for k in data[0]}
    acts=out['action'].astype('i4')
    if not stream:assert not np.any(acts==3)
    if a.budget=='never':assert not np.any(acts)
    if a.budget=='always':assert np.all(acts>0)
    with a.out.open('xb') as f:
        np.savez_compressed(f,**out,run=name,policy=(policy or ''),budget=a.budget)
    print(json.dumps(dict(run=name,policy=policy,n=len(rows),calls=int((acts>0).sum()),
        actions=np.bincount(acts,minlength=4 if t==3 else 2).tolist(),out=str(a.out))))
if __name__=='__main__':run(options())
