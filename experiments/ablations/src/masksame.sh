#!/usr/bin/env bash
source src/env.sh
gpu=$1
for spec in "${@:2}";do
 t="${spec%:*}"
 s="${spec#*:}"
 batch=64
 bash src/gpu.sh "$gpu" src/predict_same.py "$t" "$s" mask --batch "$batch" --panels "b210,archive,new$t"
done
