#!/usr/bin/env bash
source src/env.sh
gpu=$1; model=$2
if [ "$gpu" = cpu ];then test "$model" = small;fi
for task in estimate stream recover;do
 target="demo/${task}_$model.npz"
 if [ -e "$target" ];then continue;fi
 bash run_v41.sh "$gpu" "$task" "demo/$task.npy" "$target" --model "$model" --batch 12
done
bash src/cpu.sh tests/demo41.py "$model"
