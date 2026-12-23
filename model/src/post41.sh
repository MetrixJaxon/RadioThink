#!/usr/bin/env bash
# Continue one completed SFT checkpoint. Optional local predecessor is the
# experiment name, not a system PID. Lock waits have a fixed upper bound.
source src/env.sh
t=$1; seed=$2; gpus=$3; batch=$4; dep=${5:-}
[[ "$t/$seed" =~ ^(3/4103|3/4407|4/4231|4/4537)$ ]]
[[ "$gpus" =~ ^[0-3](,[0-3])*$ ]]
[[ "$batch" =~ ^[0-9]+$ ]]
run=t${t}_lora$seed
first=${gpus%%,*};last=${gpus##*,}
if [ -n "$dep" ];then
  [[ "$dep" =~ ^[a-zA-Z0-9_.-]+$ ]]
  test "$(cat "control/$dep/node")" = "$(hostname -s)"
  test -e "$RUNTIME/gpu$first.lock"
  echo "Checking local predecessor $dep for $run"
  flock -w 600 "$RUNTIME/gpu$first.lock" true
  for i in {1..50};do
    if test -s "control/$dep/exit";then break;fi
    sleep 0.25
  done
  test "$(cat "control/$dep/exit")" = 0
fi
test -s "weights/$run/done.json"
test ! -e "weights/t${t}_grpo$seed"
test ! -e "weights/t${t}_head$seed"
sha256sum --check --status control/prior_calibration.sha256
if [ ! -s "artifacts/roll/$run/complete.json" ];then
  echo "TABLE $run"; date -u
  bash src/rollgroup.sh "$run" "$t" "$batch" "$gpus"
fi
echo "PAIR $run";date -u
pair=$first
if [ "$first" != "$last" ];then pair="$first,$last";fi
bash src/pgpair.sh "$run" "$t" "$seed" "$pair"
echo "CHECK $run"
bash src/cpu.sh tests/check_pg.py "$run" "$t"
echo "DONE $run"
