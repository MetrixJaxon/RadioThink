#!/usr/bin/env bash
source src/env.sh
j=$1; gpu=$2
bash src/gpu.sh "$gpu" src/nested.py reader "$j"
"$PY4" -Bu src/nested.py make "$j" 16
