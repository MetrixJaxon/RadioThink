#!/usr/bin/env bash
source src/env.sh
gpu=$1
for spec in "${@:2}";do
  IFS=: read -r task seed mode arm <<< "$spec"
  if test -z "$arm";then arm=full;fi
  export RT_PILOT=0
  if [ "$mode" == "pilot" ];then export RT_PILOT=1; mode=train;fi
  if [ "$mode" == 'train' ];then export RT_ABL=$arm;else export RT_ABL=full;fi
  bash src/gpu.sh "$gpu" src/predict_plus.py "$task" "$seed" "$mode" "$arm" --batch 64
done
