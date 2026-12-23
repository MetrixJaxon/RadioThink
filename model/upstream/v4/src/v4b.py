"""Run the exact same frozen reader and controller implementations on versioned v4b inputs.
The layout is identical, with the stress domain added. All paths below are under the v4 run.
"""
from pathlib import Path
import argparse,sys,os,hashlib,json,time
import data
P=Path(__file__).resolve().parents[1]
B=P/'guarded'
def configure():
    data.R=B;data.S=B/'stage'
    data.TRAIN=['source_train','sim_train','stress_train']
    data.DEV=['source_dev','sim_dev','stress_dev']
    data.TEST=['archive','source_hold','sim_hold','stress_hold','b210']
def freeze():
    files={}
    for k in ['fusion','physics','posterior','neural']:
        for i in range(6):
            d=B/'weights'/(k+'_'+str(i))
            ck=d/'best.pt'
            files[str(ck.relative_to(P))]=hashlib.sha256(ck.read_bytes()).hexdigest()
            assert files[str(ck.relative_to(P))]==json.loads((d/'complete.json').read_text())['sha256']
        if k!='neural':
            w=B/'weights'/('policy_'+k)
            ck=w/'best.pt'
            files[str(ck.relative_to(P))]=hashlib.sha256(ck.read_bytes()).hexdigest()
            assert files[str(ck.relative_to(P))]==json.loads((w/'complete.json').read_text())['sha256']
    for name in ('adaptive_tools','rate_prior','build_b','stress_data','policy','reader','train_policy','train_reader','evaluate','data','v3_bridge','physics','v4b'):
        ck=P/'src'/(name+'.py')
        files[str(ck.relative_to(P))]=hashlib.sha256(ck.read_bytes()).hexdigest()
    p=B/'config/frozen_manifest.json'
    if p.exists():assert json.loads(p.read_text())['files']==files
    else:p.write_text(json.dumps(dict(files=files,time=time.time(),dev='Post-v4a engineering iteration. Historical B210 informed the stress scenarios. No hardware labels for training or selection.'),indent=2))
    print('FROZEN',len(files))
if __name__=='__main__':
    configure()
    p=argparse.ArgumentParser()
    p.add_argument('operation',choices=['reader','policy','freeze','predict'])
    p.add_argument('--mode',choices=['fusion','physics','posterior','neural'])
    p.add_argument('--fold',type=int,choices=range(6))
    p.add_argument('--epochs',default=44,type=int)
    p.add_argument('--batch',default=1536,type=int)
    p.add_argument('--lr',default=.0025,type=float)
    arg=p.parse_args()
    if arg.operation=='reader':
        import train_reader
        train_reader.main(arg)
    elif arg.operation=='policy':
        import train_policy
        train_policy.train(arg.mode)
    elif arg.operation=='freeze':freeze()
    elif arg.operation=='predict':
        import evaluate
        evaluate.predict(arg.mode)
