"""Lock supervised and policy weights, code and held-out protocols by task."""
from defs41 import *
import sys
PLAN=json.loads((R/'config/analysis.json').read_text())
E3=EVAL+['new3'];E4=['hold','archive','b210','new4']
def seeds(t):return [PLAN[k][str(t)] for k in ['primary','replicate']]
def runs(t):
    d=['t%d_small'%t,'t%d_smallrf'%t]
    for s in seeds(t):d+=['t%d_%s%d'%(t,m,s) for m in ['frozen','lora']]
    return d
def pg(run):
    if '_lora' not in run:return []
    return [run.replace('_lora','_'+op) for op in ['head','grpo']]
def pg_all(run):
    return pg(run)+([run.replace('_lora','_pair')] if '_lora' in run else [])
def models41(t):
    return [h for k in runs(t) for h in [k]+pg_all(k)]
def dest(t):return R/('config/sealed%d.json'%t)
def evaldir(t):
    p=A/('eval%d'%t);p.mkdir(exist_ok=True);return p
def files_to_track(t):
    refs=['config/plan.json','config/analysis.json','config/stats%d.npz'%t,'artifacts/t%d/train.json'%t,'artifacts/t%d/dev.json'%t]
    refs+=['weights/trees/dev%d.json'%t]
    refs+=['config/supplement.json','control/supplement.sha256','src/paired41.py','src/paired41.sh','tests/check_allocation.json']
    refs+=(['weights/trees/gain3.npz','tests/centered.json'] if t==3 else ['weights/trees/initial4.npz','weights/trees/extra4.npz'])
    refs+=['tests/physical_equivalence.json','tests/data_groups.json','tests/preflight.json','tests/dev_pipeline.json',
           'tests/check_metrics.py','tests/metric_checks.json','tests/check_pg.py','tests/weight_delta.py',
           'tests/check_inference.py','tests/preflight.py','tests/check_tools.py',
           'src/env.sh','src/pgpair.sh','src/rollgroup.sh','src/post41.sh','src/stage.sh',
           'tests/overlap41.py','tests/overlap%d_dev.json'%t,'src/finish41.sh','src/reference41.sh','src/evaluate41.sh',
           'tests/verify_release.py','tests/timing41.py','src/score41.sh','infer41.py',
           'tests/independent.py','tests/independent_dev.json']
    common=['net41','defs41','sync41','roll_core','rollout','grpo41','trees41','live41','ledger41','newpanel','predict41','controls41','metrics41','score41','diagnostics41','q4','t4phy41','pack41']
    refs+=['src/'+k+'.py' for k in common+(['fit3','nested','centered41'] if t==3 else ['fit4','prep4'])]
    refs+=['src/launch.sh','src/gpu.sh','src/cpu.sh','src/ddp.sh','src/after41.sh','src/cache41.sh','src/place41.py','src/paired_after_roll.sh']
    if t==3 and (R/'tests/recovery4407/event.json').exists():
        refs+=['tests/recovery4407/'+s for s in ('event.json','driver.txt','before.sha256','before/meta.json','before/history.json','before/steps.jsonl','before/sync.json','before/node09.log')]
        refs+=['src/relay4407.sh','src/pool41.py']
    return refs
def seal(t):
    assert not dest(t).exists()
    refs=files_to_track(t);info={}
    pre=json.loads((R/'tests/preflight.json').read_text())
    for name,val in pre['controls'].items():assert sha(R/name)==val,name
    for line in (R/'control/supplement.sha256').read_text().splitlines():
        val,name=line.split();assert sha(R/name)==val,name
    for name,val in pre['caches'].items():
        if name.startswith('artifacts/t%d/'%t):assert sha(R/name)==val,name
    for run in runs(t):
        if '_lora' in run or '_frozen' in run:
            refs.append('tests/weight_delta/'+run+'.json')
        if '_lora' in run:
            refs.append('tests/weight_delta/'+run+'_policies.json')
            refs.append('tests/weight_delta/'+run+'_paired.json')
            refs.append('artifacts/roll/'+run+'/complete.json')
    for s in seeds(t):
        d='t%d_lora%d'%(t,s);z=d.replace('_lora','_frozen')
        for k in [d,z]:
            opts=json.loads((W/k/'meta.json').read_text())['args']
            assert opts['seed']==s and opts['epochs']==(3 if t==3 else 9)
            assert opts['batch']==(256 if t==3 else 128)
        for k in pg_all(d):
            opts=json.loads((W/k/'meta.json').read_text())['args']
            assert opts['seed']==s+1100 and opts['epochs']==(5 if t==3 else 10)
            assert opts['parent']==d and opts['head']==('_head' in k)
            if '_pair' in k:
                assert json.loads((W/k/'meta.json').read_text())['supplement']==sha(R/'config/supplement.json')
    for k in models41(t):
        p=W/k
        d=json.loads((p/'done.json').read_text())
        assert sha(p/'best.pt')==d['sha256']
        m=json.loads((p/'meta.json').read_text())
        history=json.loads((p/'history.json').read_text())
        assert len(history)==m['args']['epochs']
        vals=[r['valid']['score'] for r in history]
        assert abs(d['best']-(min(vals) if t==3 else max(vals)))<1.e-7
        assert not d.get('smoke',False) and not m['args'].get('mini',False)
        if 'parent_hash' in d:
            assert sha(W/m['parent']/'best.pt')==d['parent_hash']
            assert m['ffn_lora']==(0 if '_head' in k else 1179648)
            assert m['n']==(236600 if t==3 else 14329)
        else:
            assert m['plan']==sha(R/'config/plan.json')
            q=json.loads((p/'sync.json').read_text())
            assert q['n_blocks']==(36 if '_lora' in k else 0) and q['frozen_no_grad']
            assert q.get('max_difference',q.get('max_param_difference'))==0
            assert m['params']['lora']==(66060288 if '_lora' in k else 0)
            assert all(e.get('max_param_delta',e.get('sync'))==0 for e in history)
            refs.append('weights/'+k+'/sync.json')
        info[k]=dict(best=d['best'],epoch=vals.index(d['best'])+1,steps=d['steps'],hash=d['sha256'])
        for name in ['best.pt','history.json','meta.json','done.json']:refs.append('weights/'+k+'/'+name)
    # Revalidate ancestor seals; no write in the v4 directory.
    inherited=json.loads((V/'refined/config/frozen.json').read_text())['files']
    for name,h in inherited.items():assert sha(V/name)==h,name
    for name,h in pre['ancestors'].items():
        assert sha(V/name)==h,name
        inherited[name]=h
    for name in ['src/challenge.py','src/score.py','config/frame_map.json','refined/config/frozen.json','guarded/tests/data_splits.json']:
        inherited[name]=sha(V/name)
    for name in sorted((V/'weights/frequency').glob('*')):
        if name.is_file():inherited[str(name.relative_to(V))]=sha(name)
    assert len(info)==12
    data=dict(task=t,models=info,supplementary_models=[k for k in info if '_pair' in k],files={s:sha(R/s) for s in refs},parents=inherited,when_node_time=time.time(),
              action_budget=.50,replication_seed=741961813 if t==3 else 564198154,groups=PLAN['new_seed_groups']['T%d'%t],per_group=64,
              scope='Historical v4 archive, synthetic holds and same B210 panel. History is not blind. New simulated receivers generated after this lock.')
    dump(dest(t),data,exclusive=True)
    print('SEALED',t,len(info),sha(dest(t)))
def check(t,full=False):
    p=json.loads(dest(t).read_text())
    assert p['task']==t
    for name,value in p['files'].items():
        if full or not name.endswith(('.pt','.npz')):assert sha(R/name)==value,name
    if full:
        for name,value in p['parents'].items():assert sha(V/name)==value,name
    return p
if __name__=='__main__':
    t=int(sys.argv[1])
    if len(sys.argv)>2:check(t,True);print('VERIFIED',t)
    else:seal(t)
