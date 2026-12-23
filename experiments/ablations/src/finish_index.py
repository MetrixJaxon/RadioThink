"""Build a read-only view of the input files and a self-contained result archive."""
from pathlib import Path
import os,re,sys,hashlib,json,zipfile
R=Path(__file__).resolve().parents[1]
Q=R/'finish';V=Q/'work'/'v4ab';W=Q/'weights'
P=R.parent/'radiothink_v41_20261217T0746Z'/'weights'
def read(f):return json.loads(f.read_text())
def link(p,target):
    assert target.is_dir()
    if p.is_symlink():assert p.resolve()==target.resolve()
    elif not p.exists():p.symlink_to(target,target_is_directory=True)
    else:raise FileExistsError(p)
def index():
    assert R.name=='radiothink_v4ab_20261217T1551Z'
    for k in ['config','src','result','artifacts']:link(V/k,R/k)
    W.mkdir(exist_ok=True)
    for k in ('analysis','tables'):(V/k).mkdir(exist_ok=True)
    names=sorted(p.parent for p in (R/'weights').glob('*/done.json') if not p.parent.is_symlink() and p.parent.name.startswith(('ab_','ab4_','alignment_')))
    for t,ss in [(3,[4103,4407]),(4,[4231,4537])]:
        names.extend(P/f't{t}_{j}{s}' for j in ['lora','grpo'] for s in ss)
    rows=[]
    for p in names:
        assert p.parent in (P,R/'weights')
        link(W/p.name,p);info=read(p/'done.json')
        w=W/p.name/('final.pt' if p.name.startswith('alignment_') else 'best.pt')
        assert w.stat().st_size>0
        rows.append(dict(id=p.name,sha256=info['sha256'],parent=info.get('parent_hash'),path=w.relative_to(Q).as_posix()))
    assert len(set(a['id'] for a in rows))==len(rows)
    if '--partial' not in sys.argv:assert len(rows)==114,len(rows)
    (W/'index.json').write_text(json.dumps(dict(server=str(R),weights=rows),indent=2))
    print('indexed',len(rows))
def finish():
    fs=[V/'study_report.md',*sorted((V/'tables').glob('*.csv')),*sorted((V/'figures').glob('*.svg')),*sorted((V/'analysis').glob('*.json'))]
    assert len(list((V/'figures').glob('*.svg')))==8
    assert len(list((V/'tables').glob('*.csv')))>=25
    assert '复核草稿' not in fs[0].read_text() and read(V/'analysis/integrity.json')['weights']==114
    pack=Q/'RadioThink_v4_ablation_results.zip'
    tmp=pack.with_suffix('.part')
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for p in fs:z.write(p,p.relative_to(V).as_posix())
        z.write(W/'index.json','weights_index.json')
        for p in ('protocol_cn.md','tablekeys.md','external_cn.md'):z.write(V/p,p)
    with zipfile.ZipFile(tmp) as z:assert z.testzip() is None
    tmp.replace(pack)
    sig=hashlib.sha256(pack.read_bytes()).hexdigest()
    (Q/'COMPLETE.sha256').write_text(sig+'  '+pack.name+'\n')
    print('ready',pack,sig)
if __name__=='__main__':
    if '--zip' in sys.argv:finish()
    else:index()
