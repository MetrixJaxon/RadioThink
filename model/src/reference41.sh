#!/usr/bin/env bash
source src/env.sh
t=$1;gpus=$2
test -s "config/sealed$t.json"
test -s "artifacts/eval$t/replication.json"
IFS=',' read -ra cards <<< "$gpus"
if [ ! -s "artifacts/eval$t/new_v3.npz" ]; then
 declare -a pids=()
 for r in "${!cards[@]}";do
    bash src/gpu.sh "${cards[$r]}" src/controls41.py newv3 "$t" "$r" "${#cards[@]}" >"logs/ref${t}_$r.log" 2>&1 &
    pids+=("$!")
 done
 rc=0
 for child in "${pids[@]}";do wait "$child" || rc=1;done
 test "$rc" = 0
 if [ "${#cards[@]}" -gt 1 ];then
    bash src/cpu.sh src/controls41.py join "$t"
 fi
fi
bash src/cpu.sh src/controls41.py cpu "$t"
