#!/usr/bin/env bash
# One fold per host; four complementary model variants per host. No distributed gradients.
set -euo pipefail
source src/env.sh
h=$(hostname -s)
exec 9>"control/readersb_$h.lock"
flock -n 9 || exit 9
case "$h" in
 node04) fold=0;; node10) fold=1;; node09) fold=2;;
 node02) fold=3;; node06) fold=4;; node08) fold=5;;
 *) echo "unsupported host $h";exit 7;;
esac
export PACKED="$RUNTIME/packed_b"
mkdir -p "$PACKED"
for panel in source_dev sim_dev stress_dev source_train sim_train stress_train; do
   for check in $(seq 1 440);do
      test ! -e control/stop_readers || exit 19
      if [[ -f "guarded/stage/packed/$panel.json" ]];then break;fi
      sleep 5
   done
   test -f "guarded/stage/packed/$panel.json"
   for ext in _x.npy _supervision.npz;do
      x="${panel}${ext}"
      if [[ ! -e "$PACKED/$x" ]];then
         cp "guarded/stage/packed/$x" "$PACKED/$x.part"
         mv "$PACKED/$x.part" "$PACKED/$x"
      fi
      stat -c "%n %s" "$PACKED/$x"
   done
done
for check in $(seq 1 90);do
   test -f "control/stressq_$h.exit" && break
   sleep 5
done
test "$(cat "control/stressq_$h.exit")" = 0
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
declare -a ids=()
k=0
for mode in fusion physics posterior neural;do
  CUDA_VISIBLE_DEVICES=$k "$PY4" -Bu src/v4b.py reader --mode "$mode" --fold "$fold" >"logs/bfit_${mode}_${fold}.log" 2>&1 &
  ids+=("$!")
  k=$((k+1))
done
echo "${ids[@]}" >"control/bfit_$h.pid"
rc=0
for p in "${ids[@]}";do wait "$p" || rc=1;done
echo "$rc" >"control/bfit_$h.exit"
exit "$rc"

