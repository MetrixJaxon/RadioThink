"""Three seeds, validation-only early stopping, all input states from held-out readers."""
from pathlib import Path
import torch,sys,json,hashlib,math,time,os
import numpy as np
from edge_net import Edge,BRANCH
from edge_data import F,R,B,TRAIN,DEV
from reader import per_target,scale_y
def data(tags,mode,branch):
    d=os.environ.get('EDGE_STAGE',str(F/'stage'))
    def load(k):
        prefix=mode+'_'+str(int(branch!='base'))+'_'+k+'.npy'
        return torch.from_numpy(np.concatenate([np.load(Path(d)/t/prefix,mmap_mode='r') for t in tags])).cuda()
    ys=[np.load(B/'stage/packed'/(t+'_supervision.npz'))['y'] for t in tags]
    y=torch.from_numpy(np.concatenate(ys).astype('f4')).cuda()
    return load('profile'),load('aux'),y
def main(mode,branch,j):
    assert mode in ('physics','fusion') and branch in BRANCH and 0<=j<=2
    target=F/'weights'/('%s_%s_%d'%(mode,branch,j));target.mkdir(exist_ok=True)
    if (target/'complete.json').exists():return
    seed=[3701,4701,5701][j]
    torch.manual_seed(seed);np.random.seed(seed)
    start=time.time()
    x,a,y=data(TRAIN,mode,branch);xv,av,yv=data(DEV,mode,branch)
    scale=scale_y(y)
    model=Edge(branch).cuda();model.fit_norm(x,a)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.01,fused=True)
    count=sum(p.numel() for p in model.parameters())
    print('fit',mode,branch,j,x.shape,a.shape,count,torch.cuda.get_device_name())
    def error(p,q):return per_target(q,p[:,None],scale)[:,0].sum(-1).mean()
    best=np.inf;history=[];bestat=0;epochs=26
    for e in range(epochs):
        lr=.002*min(1.,(e+1)*.5)*(.08+.92*(1+math.cos(e*math.pi/epochs))/2.)
        for pg in optimizer.param_groups:pg['lr']=lr
        model.train();train=[]
        for ix in torch.randperm(len(y),device='cuda').split(1024):
            xb=x[ix];ab=a[ix];yb=y[ix]
            pred=model(xb,ab)
            loss=error(pred,yb)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
            optimizer.step();train.append(loss.detach())
        model.eval()
        with torch.no_grad():
            p=torch.cat([model(v,w) for v,w in zip(xv.split(1024),av.split(1024))])
            score=error(p,yv).item()
            mae=abs(p-yv[:,:4])
            mae[:,2]*=yv[:,4]*len(yv)/yv[:,4].sum()
            mae=mae.mean(0).cpu().tolist()
        assert math.isfinite(score)
        if score<best:
            best=score;bestat=e+1
            torch.save(dict(model=model.state_dict(),branch=branch,mode=mode,seed=seed,epoch=e+1),target/'tmp.pt')
            (target/'tmp.pt').replace(target/'best.pt')
        history.append(dict(epoch=e+1,train=float(torch.stack(train).mean()),dev=score,valid_mae=mae))
        print(e+1,'score',round(score,6),'mae',np.round(mae,7),'best',bestat,'sec',round(time.time()-start,1))
        if e+1>=16 and bestat<=e+1-8:break
    artifact=dict(mode=mode,branch=branch,seed=seed,n=len(y),epochs=len(history),best_epoch=bestat,best_score=best,
          parameters=count,seconds=time.time()-start,sha256=hashlib.sha256((target/'best.pt').read_bytes()).hexdigest())
    (target/'history.json').write_text(json.dumps(history,indent=1))
    (target/'complete.json').write_text(json.dumps(artifact,indent=2))
    print('DONE',artifact)
if __name__=='__main__':main(sys.argv[1],sys.argv[2],int(sys.argv[3]))
