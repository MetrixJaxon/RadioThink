#!/usr/bin/env bash
source src/env.sh
run=$1;task=$2;id=$3;gpus=$4
IFS=',' read -ra cards <<< "$gpus"
# Recheck cards at the stage boundary: another experiment may have acquired
# an early finishing shard. If needed run both policies in sequence.
eligible=()
for gpu in "${cards[@]}"; do
  used=$(nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits)
  if [ "$used" -le 450 ]; then eligible+=("$gpu");else echo "skip busy GPU $gpu";fi
done
if [ "${#eligible[@]}" -eq 0 ];then exit 11;fi
cards=("${eligible[@]}")
echo "Policy GPU(s) ${cards[*]}"
epochs=5
if [[ "$task" == 4 ]];then epochs=10;fi
bash src/gpu.sh "${cards[0]}" src/grpo41.py "$run" "t${task}_grpo$id" "$task" --seed "$((id+1100))" --epochs "$epochs" >"logs/t${task}_grpo$id.log" 2>&1 &
a=$!
if [ "${#cards[@]}" -eq 1 ];then wait "$a";fi
bash src/gpu.sh "${cards[-1]}" src/grpo41.py "$run" "t${task}_head$id" "$task" --seed "$((id+1100))" --epochs "$epochs" --head >"logs/t${task}_head$id.log" 2>&1 &
b=$!
rc=0
if [ "${#cards[@]}" -gt 1 ];then wait "$a" || rc=1;fi
wait "$b" || rc=1
exit "$rc"
