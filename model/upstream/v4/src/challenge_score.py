"""Read challenge labels only after all inference shards have committed."""
from challenge import R,D,N,GROUPS,C,check
from frequency import rho,recover
from score import summary,bootstrap,policy,same_mix,paired,utility_loss
import numpy as np,json
def read(t):
    panels=[]
    for i in range(GROUPS):
        with np.load(C/'artifacts'/('t%d_%02d.npz'%(t,i)),allow_pickle=False) as q:
            panels.append(dict(q))
    return {k:np.concatenate([p[k] for p in panels]) for k in panels[0]}
def sub(p,s):return {k:v[s] for k,v in p.items()}
def t3(z,p):
    y=z['y'];g=z['group']
    ans=dict(n=len(y),n_devices=len(np.unique(g)),neutral_v3=summary(y,p['v3']),cycle_rule=summary(y,p['rule']))
    for m in ('fusion','physics'):
        d={k[len(m):]:v for k,v in p.items() if k.startswith(m)}
        settings=json.loads((R/'guarded/weights'/('policy_'+m)/'complete.json').read_text())
        price=settings['thresholds']
        scale=np.array(settings['train_scale'])
        ans[m]={}
        for kind,k in [('single',2),('stream',3)]:
            final,a,post,raw,_=policy(d,k,price[kind]['50'])
            prior,_,allprior,_,_=policy(d,k,price[kind]['50'],True)
            cnt=np.bincount(a,minlength=k+1)
            before=post[:,0]
            s=dict(initial=summary(y,before),adaptive=summary(y,final),unchecked=summary(y,raw),
                matched_random_mae=same_mix(y,post,cnt),all_calibrated=summary(y,post[:,2]),all_calibrated_causal=summary(y,allprior[:,2]),causal=summary(y,prior),
                counts=cnt.tolist(),call_rate=float(1-cnt[0]/len(y)),extra_samples=float(np.mean(a==3)*3072),
                initial_loss=float(utility_loss(y,before,scale).mean()),adaptive_loss=float(utility_loss(y,final,scale).mean()),
                matched_random_loss=float(np.dot(cnt,[utility_loss(y,post[:,j],scale).mean() for j in range(k+1)])/len(y)),
                paired_vs_initial=paired(y,before,final),ci95_mae_reduction_vs_neutral_v3=bootstrap(y,p['v3'],final,g),
                ci95_mae_reduction_vs_initial=bootstrap(y,before,final,g))
            ans[m][kind]=s
    return ans
def t4(z,p,x):
    y=z['y'];g=z['group'];ref=z['ref']
    yes=p['query']&p['verify']
    def calc(v,bw):
        u=np.concatenate([recover(x[i:i+128],v[i:i+128],bw[i:i+128]) for i in range(0,len(x),128)])
        return np.stack((abs(v-y[:,0]),abs(bw-y[:,1]),rho(ref,u,64),rho(ref,u,1024)),1)
    legacy=calc(p['welch'],p['bw1'])
    base=calc(p['center'],p['bw0'])
    alt=calc(p['center'],p['bw1'])
    final=np.where(yes[:,None],alt,base)
    counter=base+(alt-base)*p['verify'][:,None]*p['query'].mean()
    def assess(a):return dict(zip(['fc_mae','bw_mae','rho64','rho1024'],a.mean(0).tolist()))
    def ci(a):
        row=np.stack([a[g==i].mean(0) for i in np.unique(g)])
        idx=np.random.default_rng(342).integers(0,len(row),size=(1500,len(row)))
        return np.percentile(row[idx].mean(1),[2.5,97.5],axis=0).T.tolist()
    return dict(n=len(y),devices=len(np.unique(g)),legacy_requested=int(p['v3request'].sum()),calls=int(p['query'].sum()),adopted=int(yes.sum()),
         neutral_v3_two_pass=assess(legacy),guard_only=assess(base),adaptive=assess(final),random_matched=assess(counter),
         ci_order=['fc_mae','bw_mae','rho64','rho1024'],ci95_adaptive_minus_v3=ci(final-legacy),ci95_adaptive_minus_initial=ci(final-base))
def main():
    check()
    a=read(3);b=read(4)
    print('Both counterfactual panels committed')
    za=dict(np.load(D/'y3.npz'));del za['ref']
    zb=dict(np.load(D/'y4.npz'))
    x=np.load(D/'t4.npy',mmap_mode='r')
    out={}
    for i,tag in enumerate(['flat','multipath','chirp','matched_impulsive','all']):
        ma=za['regime']==i if i<4 else np.ones(len(za['regime']),bool)
        mb=zb['regime']==i if i<4 else np.ones(len(zb['regime']),bool)
        out[tag]={'T3':t3(sub(za,ma),sub(a,ma)),'T4':t4(sub(zb,mb),sub(b,mb),x[mb])}
        print(tag,out[tag]['T3']['fusion']['single']['adaptive']['mae'],out[tag]['T4']['adaptive'])
    with (C/'results/metrics.json').open('w') as h:json.dump(out,h,ensure_ascii=False,allow_nan=False,indent=2)
    print('COMMITTED')
if __name__=='__main__':main()
