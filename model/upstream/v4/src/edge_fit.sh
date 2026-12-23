#!/usr/bin/env bash
set -euo pipefail
source src/env.sh
h=$(hostname -s)
exec 9>"control/edge_fit_$h.lock"
flock -n 9 || exit 9
case "$h" in
    node02) mode=fusion;seed=0;;node06) mode=fusion;seed=1;;node08) mode=fusion;seed=2;;
    node04) mode=physics;seed=0;;node09) mode=physics;seed=1;;node10) mode=physics;seed=2;;
    *) exit 9;;
esac
export EDGE_STAGE="$RUNTIME/edges"
for tag in source_train sim_train stress_train source_dev sim_dev stress_dev;do
    test -f "refined/stage/$tag/ready.json"
    mkdir -p "$EDGE_STAGE/$tag"
    for f in refined/stage/$tag/"$mode"_*.npy;do
        cp "$f" "$EDGE_STAGE/$tag/"
    done
done
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
k=0;ids=()
for branch in base cycle no_cross no_harmonics;do
    CUDA_VISIBLE_DEVICES=$k "$PY4" -Bu src/edge_train.py "$mode" "$branch" "$seed" >"logs/edge_${mode}_${branch}_$seed.log" 2>&1 &
    ids+=("$!");k=$((k+1))
done
rc=0
for p in "${ids[@]}";do wait "$p" || rc=1;done
echo "$rc" > "control/edge_fit_$h.exit"
exit "$rc"
