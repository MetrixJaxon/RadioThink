#!/usr/bin/env bash
# Start F on a free middle card of an existing four-rank rollout.
# No GPU is reserved during the wait. The main E and H jobs use 0 and 3.
source src/env.sh
task=$1;seed=$2;prior=$3
[[ "$task/$seed" = "3/4103" || "$task/$seed" = "4/4537" ]]
[[ "$prior" =~ ^[0-9a-zA-Z_]+$ ]]
test "$(cat "control/$prior/node")" = "$(hostname -s)"
folder="artifacts/roll/t${task}_lora$seed"
test ! -e "weights/t${task}_pair$seed"
echo "Waiting for $prior"
for i in {1..2100};do
  if test -s "$folder/complete.json";then break;fi
  if test -s "control/$prior/exit";then break;fi
  sleep 2
done
test -s "$folder/complete.json"
for card in 1 2;do
  test ! -e "weights/t${task}_pair$seed"
  if bash src/paired41.sh "$card" "$task" "$seed";then exit 0;else rc=$?;fi
  if [[ "$rc" != 11 && "$rc" != 12 ]];then exit "$rc";fi
done
echo "Both GPUs busy"
exit 11
