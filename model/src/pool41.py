"""Parallelize the existing rollout command on independently available GPUs.
A directory lease is atomic across NFS clients. Each shard uses exactly the same
rank, world, batch, seed and frozen checkpoint as an ordinary sharded rollout.
No training, test labels or modification of another worker's outputs.
"""
from pathlib import Path
import sys,os,json,hashlib,socket,time,subprocess
R=Path(__file__).resolve().parents[1]
RUN='t3_lora4103'
OUT=R/'artifacts/roll'/RUN
CTRL=R/'control/parts4103'
WORLD=16
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def expected(rank):
    for name,n in [('dev',22528),('train',236600)]:
        for i in range(rank*2048,n,WORLD*2048):yield OUT/('%s_%06d.npz'%(name,i))
    yield OUT/('test_%d.json'%rank)
def main(join):
    q=R/'weights'/RUN
    assert Path.cwd().resolve()==R and not (OUT/'complete.json').exists()
    assert (R/'control/t3_lora4103/exit').read_text().strip()=='0'
    parent=sha(q/'best.pt')
    assert parent==json.loads((q/'done.json').read_text())['sha256']
    CTRL.mkdir(exist_ok=True);OUT.mkdir(exist_ok=True,parents=True)
    call=[sys.executable,'-Bu','src/rollout.py',RUN,'3']
    for i in range(WORLD):
        lease=CTRL/('part%02d'%i)
        if join:
            r=json.loads((lease/'ready.json').read_text())
            assert r['parent']==parent and r['rank']==i and r['world']==WORLD
            for path in expected(i):assert r['files'][path.name]==sha(path),path
            continue
        try:lease.mkdir()
        except FileExistsError:continue
        rec=dict(host=socket.gethostname(),gpu=os.environ['CUDA_VISIBLE_DEVICES'],batch=80,
                 pid=os.getpid(),rank=i,world=WORLD,parent=parent)
        print('BEGIN',i,rec)
        (lease/'worker.json').write_text(json.dumps(rec,indent=2)+'\n')
        s=time.monotonic()
        res=subprocess.run(call+['--world',str(WORLD),'--rank',str(i),'--batch','80'])
        if res.returncode!=0:
            (lease/'failed').write_text(str(res.returncode)+'\n')
            raise SystemExit(1)
        rec.update(seconds=time.monotonic()-s,files={p.name:sha(p) for p in expected(i)})
        temp=lease/'ready.tmp';temp.write_text(json.dumps(rec,indent=2)+'\n');temp.replace(lease/'ready.json')
        print('FINISH',i,rec['seconds'])
    if join:
        subprocess.run(call+['--collect'],check=True)
        assert (OUT/'complete.json').is_file()
        print('VERIFIED',WORLD,parent)
    else:print('DONE worker')
if __name__=='__main__':main(sys.argv[1:]==['--join'])
