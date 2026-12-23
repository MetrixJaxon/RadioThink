#!/usr/bin/env bash
source src/env.sh
gpu=$1;task=$2;run=$3;label=$4
mkdir -p "$XDG_CACHE_HOME/torch/kernels"
bash src/gpu.sh "$gpu" src/rollout.py "$run" "$task" --batch 48 --chunk 384 --check
bash src/gpu.sh "$gpu" src/grpo41.py "$run" "$label" "$task" --mini --epochs 2 --batch 64
