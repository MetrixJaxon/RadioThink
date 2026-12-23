#!/usr/bin/env bash
source src/env.sh
export CUDA_VISIBLE_DEVICES=''
unset LD_LIBRARY_PATH
export PYTHONPATH="$RT41/src:$RT4/src:./workspace_data/RadioThink_Corpus_v1/environment"
/usr/local/anaconda3/envs/sealgpu/bin/python -Bu src/trees41.py "$1"
