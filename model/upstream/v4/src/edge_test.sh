#!/usr/bin/env bash
# Six evaluation splits. Each host handles an independent split.
set -euo pipefail
source src/env.sh
h=$(hostname -s)
case "$h" in
 node02) t=sim_hold;;node06) t=stress_hold;;node08) t=source_hold;;
 node04) t=b210;;node10) t=challenge;;node09) t=archive;;*) exit 8;;
esac
exec 7>"control/edge_eval_$h.lock"
flock -n 7 || exit 1
test -s refined/config/frozen.json
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
k=0;ids=()
for mode in fusion physics;do
    CUDA_VISIBLE_DEVICES=$k "$PY4" -Bu src/edge_evaluate.py predict "$t" "$mode" >"logs/evaledge_${mode}_$t.log" 2>&1 &
    ids+=("$!");k=$((k+1))
done
rc=0
for id in "${ids[@]}";do wait "$id" || rc=1;done
echo "$rc" >"control/edge_eval_$h.exit";exit "$rc"
