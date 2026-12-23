#!/usr/bin/env bash
source src/env.sh
gpu=$1
for spec in "${@:2}";do
  t="${spec%:*}"
  s="${spec#*:}"
  bash src/gpu.sh "$gpu" src/predict_matched.py "$t" "$s" mask --batch 64 --panels "b210,archive,new$t"
done
