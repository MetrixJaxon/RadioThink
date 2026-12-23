"""Collect a finite snapshot of existing jobs in the experiment directory. No launches."""
import json,hashlib,pathlib,os,shutil,datetime
from pathlib import Path
base=Path(__file__).resolve().parents[1]
out=base/'server_receipts'
assert base.name.startswith('radiothink_v4ab_') and out.parent==base
out.mkdir(exist_ok=True)
def write(name,x):
    p=out/(name+'.json')
    q=p.with_suffix('.tmp')
    q.write_text(json.dumps(x,ensure_ascii=False,sort_keys=True,indent=2)+'\n')
    q.replace(p)
def sha(p):
    with p.open('rb') as f:
        h=hashlib.sha256()
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
        return h.hexdigest()
def copy(q):
    if not q.is_file() or q.is_symlink():return
    p=out/q.relative_to(base)
    p.parent.mkdir(exist_ok=True,parents=True)
    shutil.copyfile(q,p)
data={}
for control in sorted((base/'control').glob('*')):
    if not control.is_dir():continue
    tag=control.name
    def val(f):
        p=control/f
        return p.read_text().strip() if p.is_file() else None
    data[tag]=dict(exit_code=val('exit'),node=val('node'))
for p in (base/'logs').glob('*.log'):
    if p.stat().st_size<5000000:copy(p)
for p in (base/'artifacts/roll').glob('ab*/complete.json'):copy(p)
for p in (base/'artifacts/roll').glob('ab*/test_*.json'):copy(p)
suffixes={'.json','.py','.sh','.npz'}
src={str(p.relative_to(base)):sha(p) for f in ('src','config','tests') for p in (base/f).glob('*') if p.is_file() and p.suffix in suffixes}
syms={str(p.relative_to(base)):str(p.readlink()) for t in ('weights','artifacts','artifacts/roll') for p in (base/t).glob('*') if p.is_symlink()}
done={d.parent.name:json.loads(d.read_text()) for d in (base/'weights').glob('*/done.json') if not d.parent.is_symlink()}
write('jobs',data);write('sources',src);write('links',syms);write('finished_weights',done)
write('manifest',dict(run=base.name,root=str(base),snapshot_node_time_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),jobs=len(data),artifacts=len(done)))
print('snapshotted',len(data),'jobs,',len(done),'completed weights',len(src),'source digests')
