#!/usr/bin/env bash
# One complete inference run per GPU per wave. A failure is returned to the caller.
source src/env.sh
t=$1;gpus=$2;batch=$3;shift 3
test -s "config/sealed$t.json"
test -s "artifacts/eval$t/new${t}_obs.npz"
IFS=',' read -ra cards <<< "$gpus"
test "$#" -le "${#cards[@]}"
declare -a pids=()
index=0
for run in "$@";do
 [[ "$run" =~ ^t${t}_(frozen|lora|smallrf)[0-9]*$ ]]
 bash src/gpu.sh "${cards[$index]}" src/predict41.py "$run" "$t" --batch "$batch" >"logs/eval_$run.log" 2>&1 &
 pids+=("$!")
 echo "Launched $run on ${cards[$index]}"
 index=$((index+1))
done
rc=0
for child in "${pids[@]}";do wait "$child" || rc=1;done
exit "$rc"
