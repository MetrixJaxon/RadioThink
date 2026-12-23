#!/usr/bin/env bash
source src/env.sh
export CUDA_VISIBLE_DEVICES=''
export PYTHONUTF8=1
export RADIO_CURRENT="$RT41/../radiothink_v41_20261217T0746Z"
"$PY4" -Bu src/recordstudy.py
"$PY4" -Bu src/finish_index.py
cd "$RT41/finish/work/v4ab"
"$PY4" -Bu verify_ab.py ../../weights
"$PY4" -Bu verify_external.py
"$PY4" -Bu analysis_ab.py --check-hash
"$PY4" -Bu analysis_align.py
"$PY4" -Bu verify_ab.py ../../weights --scores
for f in tables_ab.py sensitivity.py strata.py phase_score.py robustness.py figures_ab.py report_ab.py; do
 echo "$f"; "$PY4" -Bu "$f"
done
"$PY4" -Bu "$RT41/src/finish_index.py" --zip
