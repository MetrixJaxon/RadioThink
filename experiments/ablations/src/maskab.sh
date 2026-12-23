#!/usr/bin/env bash
source src/env.sh
gpu=$1
for spec in "${@:2}";do
 t="${spec%:*}"
 s="${spec#*:}"
 if test "$t" = 4;then batch=32;else batch=48;fi
 bash src/gpu.sh "$gpu" src/predict_ab.py "$t" "$s" mask --batch "$batch" --panels "b210,archive,new$t"
done
