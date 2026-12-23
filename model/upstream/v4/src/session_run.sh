#!/usr/bin/env bash
set -euo pipefail
source src/env.sh
h=$(hostname -s)
case "$h" in
  node02) offset=0;;node06) offset=4;;node08) offset=8;;node10) offset=12;;
  *) exit 9;;
esac
exec 8>"control/session_$h.lock"
flock -n 8 || exit 9
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
ids=()
for gpu in 0 1 2 3;do
    rank=$((offset+gpu))
    CUDA_VISIBLE_DEVICES=$gpu "$PY4" -Bu src/session_eval.py "$rank" 16 >"logs/session_rank$rank.log" 2>&1 &
    ids+=("$!")
done
rc=0;for id in "${ids[@]}";do wait "$id" || rc=1;done
echo "$rc" >"control/session_$h.exit";exit "$rc"
