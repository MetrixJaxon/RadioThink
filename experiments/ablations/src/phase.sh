#!/usr/bin/env bash
source src/env.sh
gpu=$1;export RT_STUDY="$2";shift 2
[[ "$RT_STUDY" =~ ^[12]$ ]]
[[ "$gpu" =~ ^[0-3]$ ]]
bash src/gpu.sh "$gpu" src/phase_probe.py "$@"
