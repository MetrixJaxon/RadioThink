#!/usr/bin/env bash
source src/env.sh
gpu=$1;shift
bash src/gpu.sh "$gpu" src/predict_ab.py "$@"
