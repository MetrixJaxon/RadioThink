#!/usr/bin/env bash
source src/env.sh
mkdir -p "$XDG_CACHE_HOME/torch/kernels" "$RUNTIME/t3"
exec 9>"$RUNTIME/cache_t3.lock"
flock -w 240 9
"$PY4" -Bu - <<'PY'
from defs41 import *
import shutil
out=Path(os.environ['RUNTIME'])/'t3'
path=A/'t3'
for split in ['dev','train']:
    info=json.loads((path/(split+'.json')).read_text())
    for name,h in info['files'].items():
        f=out/name
        if f.exists() and sha(f)==h:continue
        temp=f.with_suffix('.partial')
        shutil.copyfile(path/name,temp)
        assert sha(temp)==h
        temp.replace(f)
        print(name,h)
print('READY')
PY
