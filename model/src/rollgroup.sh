#!/usr/bin/env bash
# One sharded frozen rollout pass on currently free GPUs, then one merge.
source src/env.sh
run=$1;task=$2;batch=$3;gpus=$4
IFS=',' read -ra cards <<< "$gpus"
declare -a children=()
for r in "${!cards[@]}";do
  bash src/gpu.sh "${cards[$r]}" src/rollout.py "$run" "$task" --batch "$batch" --rank "$r" --world "${#cards[@]}" > "logs/roll_${run}_${r}.log" 2>&1 &
  children+=("$!")
done
rc=0
for child in "${children[@]}";do wait "$child" || rc=1;done
test "$rc" = 0
"$PY4" -Bu src/rollout.py "$run" "$task" --collect
