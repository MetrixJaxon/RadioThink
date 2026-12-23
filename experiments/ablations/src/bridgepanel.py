from defs41 import *
panels=Path(os.environ['RT_RUN_DIR'])/'val_panels'
valid=np.load(R/'tests/align_valid.npz')
z=np.load(panels/'task1_hierarchy_panel.npz')
ix=np.flatnonzero(z['role']==1)[valid['t1']]
d=R/'result/align'
d.mkdir(exist_ok=True,parents=True)
save(d/'target1.npz',**{k:z[k][ix] for k in ['scheme_id','family_id','order_val','snr_db','held_out_order','source_id']})
from serve import normalize
from newpanel import signals
g=np.load(panels/'task3_4_param_recovery_panel.npz')
for t,key in [(3,'cspb_eval_iq'),(4,'bridge_eval_cor_iq')]:
    x=signals(t,'archive')
    if t==3:x=x[:,0]
    z1=normalize(x);z2=normalize(g[key][valid['t%d'%t]])
    diff=np.max(abs(z1-z2),axis=(1,2))
    print(t, 'normalized differences',len(x),float(diff.max()),int((diff>1e-5).sum()))
    assert np.all(diff<.001)
print('T1',len(ix),'classes',np.bincount(z['family_id'][ix]).tolist())
