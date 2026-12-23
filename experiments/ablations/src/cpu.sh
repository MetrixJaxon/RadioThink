#!/usr/bin/env bash
source src/env.sh
export CUDA_VISIBLE_DEVICES=''
"$PY4" -Bu "$@"
