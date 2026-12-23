"""Generate disposable I/Q signals to check the complete inference call path."""
from pathlib import Path
import argparse,sys,subprocess,tempfile,json,os,time
ROOT=Path(__file__).resolve().parent
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--all', action='store_true', help='also test both repeat seeds, both forced routes, SFT and the stream input')
    p.add_argument('--report', type=Path,help='new JSON file, no signals or model outputs')
    a=p.parse_args()
    if a.report and a.report.exists():p.error('report exists')
    import numpy as np
    import torch
    if not torch.cuda.is_available():p.error('CUDA GPU required')
    steps=[('estimate',False,'dev','grpo'),('recover',False,'dev','grpo')]
    if a.all:
        steps.extend((t,True,'dev','grpo') for t in ['estimate','recover'])
        steps.extend((t,False,b,'grpo') for t in ['estimate','recover'] for b in ['always','never'])
        steps.extend((t,False,'dev','sft') for t in ['estimate','recover'])
        steps.append(('stream',False,'always','grpo'))
    env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1'}
    results=[]
    with tempfile.TemporaryDirectory(prefix='rt_check_') as d:
        tmp=Path(d)
        rng=np.random.default_rng(60211)
        t=np.arange(4096)
        n=4
        phase=np.exp(2j*np.pi*np.array([.07,-.14,.21,-.04])[:,None]*t)
        data=(rng.integers(0,2,(n,512,2))*2-1).astype('f4')
        sig=phase*np.repeat(data[:,:,0]+1j*data[:,:,1],8,axis=1)
        sig+=.15*(rng.normal(size=sig.shape)+1j*rng.normal(size=sig.shape))
        stream=np.stack([sig.real,sig.imag],1).reshape(n,2,4,1024).transpose(0,2,1,3).astype('f4')
        np.save(tmp/'stream.npy',stream,allow_pickle=False)
        np.save(tmp/'in.npy',stream[:,0].copy(),allow_pickle=False)
        for i,(task,replica,budget,model) in enumerate(steps):
            out=tmp/f'test_{i}.npz'
            argv=[sys.executable,'-B',str(ROOT/'run.py'),task,str(tmp/('stream.npy' if task=='stream' else 'in.npy')),str(out),'--batch',str(n)]
            if budget!='dev':argv.extend(['--budget',budget])
            if replica:argv.append('--replicate')
            if model!='grpo':argv.extend(['--model',model])
            stamp=time.monotonic()
            subprocess.run(argv,cwd=tmp,env=env,check=True)
            with np.load(out,allow_pickle=False) as z:
                t3=task!='recover'
                seed=((4103,4407) if t3 else (4231,4537))[replica]
                tag='t3_' if t3 else 't4_'
                assert str(z['run'])==tag+'lora'+str(seed)
                assert str(z['policy'])==(tag+'grpo'+str(seed) if model=='grpo' else '')
                assert str(z['budget'])==budget
                y=z['pred'] if t3 else z['recovered']
                expect=(n,4) if t3 else (n,2,1024)
                assert y.shape==expect and np.isfinite(y).all()
                act=z['action'].astype(int)
                assert act.shape==(n,) and np.isfinite(z['threshold']).all()
                if budget=='never':assert np.all(act==0)
                if budget=='always':assert np.all(act>0)
                val=z['values'][:,:3 if task=='stream' else 2].max(1) if t3 else z['value']
                assert np.array_equal(val>z['threshold'],act>0)
                if t3:
                    assert np.all(act<=(3 if task=='stream' else 2))
                else:
                    assert np.isfinite(z['bw']).all() and np.isfinite(z['fc']).all()
                    assert np.all((z['method']>=0)&(z['method']<np.where(act,16,7)))
                it=dict(task=task,model=model,seed=seed,budget=budget,count=n,
                        actions=int((act>0).sum()),output_shape=list(y.shape),finite=True,pass_check=True)
                results.append(it)
                print('OK',task,model,seed,budget,'%.1fs'%(time.monotonic()-stamp),flush=True)
    report=dict(input_type='temporary synthetic IQ only',data_files_retained=0,torch=str(torch.__version__),
                device=torch.cuda.get_device_name(0),checks=results)
    if a.report:
        with a.report.open('x',encoding='utf-8') as f:json.dump(report,f,indent=2)
    print('All checks passed:',len(results),flush=True)
if __name__=='__main__':main()

