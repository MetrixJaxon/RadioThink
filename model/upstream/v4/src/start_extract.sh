#!/usr/bin/env bash
set -euo pipefail
source src/env.sh
h=$(hostname -s)
exec 9>"control/extract_$h.lock"
flock -n 9 || exit 9
test -f "$RUNTIME/.bundle"
grep -q '^READY' "logs/prep_$h.log"
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
mkdir -p "$RUNTIME/cache/torch/kernels"
ids=()
for i in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES="$i" "$PY4" -Bu src/extract.py >"logs/q_${h}_${i}.log" 2>&1 &
  ids+=("$!")
done
echo "${ids[@]}" >"control/q_$h.pid"
rc=0
for p in "${ids[@]}";do wait "$p" || rc=1;done
echo "$rc" >"control/q_$h.exit"
exit "$rc"

