#!/usr/bin/env bash
# Resume only the policy fits whose independent SFT and train/dev action tables are complete.
source src/env.sh
gpu=$1
[[ $gpu =~ ^[0-3]$ ]]
for query in 3:4407:no_cyc 3:4407:no_psd 4:4537:no_evidence; do
 IFS=: read -r t s name <<< "$query"
 run="ab_${name}_t${t}_lora${s}"
 test -s "weights/$run/done.json"
 test -s "artifacts/roll/$run/complete.json"
 bash src/trainab.sh "$name" "$t" "$s" "$gpu"
done
