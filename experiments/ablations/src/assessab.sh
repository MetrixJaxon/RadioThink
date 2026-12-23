#!/usr/bin/env bash
source src/env.sh
gpu=$1
for spec in "${@:2}";do
  IFS=: read -r task seed mode arm <<< "$spec"
  if test -z "$arm";then arm=full;fi
  if [ "$mode" == 'train' ];then export RT_ABL=$arm;else export RT_ABL=full;fi
  bash src/gpu.sh "$gpu" src/predict_ab.py "$task" "$seed" "$mode" "$arm" --batch 64
done
