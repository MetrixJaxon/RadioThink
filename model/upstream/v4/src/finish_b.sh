#!/usr/bin/env bash
# Finite pipeline. Runs once training completes on all six hosts.
set -euo pipefail
source src/env.sh
export PACKED="$RUNTIME/packed_b"
for tries in $(seq 1 450);do
    count=$(find guarded/weights -name complete.json | wc -l)
    if [[ $count -ge 24 ]];then break;fi
    sleep 4
done
test "$count" -ge 24
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
k=0;ids=()
for mode in fusion physics posterior;do
  if test ! -s "guarded/weights/policy_$mode/complete.json";then
    CUDA_VISIBLE_DEVICES=$k "$PY4" -Bu src/v4b.py policy --mode "$mode" >"logs/bpolicy_$mode.log" 2>&1 &
    ids+=("$!")
  fi
  k=$((k+1))
done
for p in "${ids[@]}";do wait "$p";done
"$PY4" -Bu src/v4b.py freeze
k=0;ids=()
for mode in fusion physics posterior neural;do
   CUDA_VISIBLE_DEVICES=$k "$PY4" -Bu src/v4b.py predict --mode "$mode" >"logs/beval_$mode.log" 2>&1 &
   ids+=("$!")
   k=$((k+1))
done
for p in "${ids[@]}";do wait "$p";done
"$PY4" -Bu src/score_b.py
echo DONE

