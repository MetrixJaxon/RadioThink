#!/usr/bin/env bash
# Same protocol as masksame.sh, split by panel to use a partial unoccupied time window.
source src/env.sh
gpuid=$1
seed=$2
[[ "$seed" = 4103 || "$seed" = 4407 ]]
bash src/gpu.sh "$gpuid" src/predict_same.py 3 "$seed" mask --batch 64 --panels b210,archive
if [[ -n "${3:-}" ]];then
 bash src/gpu.sh "$gpuid" src/predict_same.py 3 "$seed" mask --batch 64 --panels new3 --only "$3" --skip-test
fi
