#!/usr/bin/env bash
set -euo pipefail
source src/env.sh
h=$(hostname -s)
exec 9>"control/t4_$h.lock";flock -n 9 || exit 9
case "$h" in
 node02) n=0;; node06) n=1;; node08) n=2;; node09) n=3;; node10) n=4;; *) exit 7;;
esac
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
test -f results/t4_build.json
ids=()
for k in 0 1 2 3;do
   rank=$((4*n+k))
   CUDA_VISIBLE_DEVICES=$k "$PY4" -Bu src/t4_qwen.py "$rank" 20 >"logs/t4gen_$rank.log" 2>&1 &
   ids+=("$!")
done
echo "${ids[@]}" >"control/t4_$h.pid"
rc=0
for p in "${ids[@]}";do wait "$p" || rc=1;done
echo "$rc" >"control/t4_$h.exit"
exit "$rc"

