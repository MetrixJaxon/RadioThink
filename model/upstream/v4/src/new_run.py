"""Prepare an empty sibling workspace for a separate reproduction. Never copies existing results or jobs."""
import re, sys, shutil,hashlib
from pathlib import Path
R=Path(__file__).resolve().parents[1]
def init(name):
    if not re.fullmatch(r'radiothink_v4_[A-Za-z0-9_-]{4,48}',name):raise ValueError('use a unique radiothink_v4_<name>')
    out=R.parent/name
    if out.exists() or out.is_symlink():raise FileExistsError(out)
    out.mkdir(mode=0o750)
    for d in ['config','control','stage','stage/oof','stage/packed','stage/merged','artifacts/predictions','results','weights','logs','demo',
              'guarded/config','guarded/stage/packed','guarded/stage/tools','guarded/stage/oof','guarded/artifacts/predictions',
              'guarded/weights','guarded/results','guarded/tests','refined/config','refined/stage','refined/weights','refined/results','refined/artifacts','refined/tests']:
        (out/d).mkdir(parents=True,exist_ok=True)
    for d in ['src','legacy','tests','report']:
        for f in (R/d).glob('*'):
            if f.is_file() and f.suffix in ('.py','.sh','.html'):
                (out/d).mkdir(exist_ok=True)
                shutil.copyfile(f,out/d/f.name)
    for f in ['config/parent_dir.txt','config/parent_src.sha256','config/frame_map.json','config/protocol.json','run_v4.sh']:
        shutil.copyfile(R/f,out/f)
    for line in (out/'config/parent_src.sha256').read_text().splitlines():
        h,k=line.split();assert hashlib.sha256((out/k).read_bytes()).hexdigest()==h
    print(out)
if __name__=='__main__':init(sys.argv[1])

