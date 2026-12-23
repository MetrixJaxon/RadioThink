#!/usr/bin/env bash
# Finite 16-shard evaluation. Preflight, then wait for every local rank.
set -euo pipefail
source src/env.sh
h=$(hostname -s)
case "$h" in
  node02) offset=0;; node06) offset=4;; node08) offset=8;; node09) offset=12;;
  *) exit 1;;
esac
exec 9>"control/challenge_$h.lock"
flock -n 9 || exit 9
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
test -s challenge/protocol.json
test -s challenge/stage/t4.npy
ids=()
for gpu in 0 1 2 3; do
  rank=$((offset+gpu))
  CUDA_VISIBLE_DEVICES=$gpu "$PY4" -Bu src/challenge_model.py "$rank" 16 >"logs/challenge_rank$rank.log" 2>&1 &
  ids+=("$!")
done
rc=0
for id in "${ids[@]}"; do wait "$id" || rc=1; done
echo "$rc" >"control/challenge_$h.exit"
exit "$rc"
