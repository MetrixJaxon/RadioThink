#!/usr/bin/env bash
# Audit all weight changes and seal only when every declared fit has completed.
source src/env.sh
t=$1
case "$t" in
  3) seeds='4103 4407';;
  4) seeds='4231 4537';;
  *)exit 81;;
esac
declare -a arms=()
for s in $seeds;do
  for k in frozen lora grpo head pair;do test -s "weights/t${t}_$k$s/done.json";done
  arms+=("t${t}_lora$s" "t${t}_frozen$s")
  bash src/cpu.sh tests/check_pg.py "t${t}_lora$s" "$t"
  bash src/cpu.sh tests/check_pg.py "t${t}_lora$s" "$t" --paired
done
bash src/cpu.sh tests/weight_delta.py "${arms[@]}"
bash src/cpu.sh src/ledger41.py "$t"
bash src/cpu.sh src/newpanel.py "$t"
bash src/cpu.sh tests/overlap41.py "$t"
