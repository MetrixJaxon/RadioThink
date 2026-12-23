#!/usr/bin/env bash
# Isolated v4.1 run, sharing the immutable v3 archive and v4 split.
set -euo pipefail
export RT41="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
export RT4="${RT4:-$(dirname "$RT41")/radiothink_v4_20261217T0458Z}"
export RT_RUN_DIR="$(cat "$RT4/config/parent_dir.txt")"
export RUNTIME="/dev/shm/$(basename "$RT41")"
export PRE="./env"
export PY4="$PRE/py311/bin/python"
export PATH="$PRE/py311/bin:$PATH"
export LD_LIBRARY_PATH="$PRE/cuda11libs:$PRE/py311/lib:/usr/local/cuda/lib64"
export PYTHONPATH="$RT41/src:$RT4/src:$RT4/legacy:$RUNTIME/base/libs:$RUNTIME/env/packages"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export TMPDIR="$RUNTIME/tmp" TORCH_EXTENSIONS_DIR="$RUNTIME/torch_ext"
export HF_HOME="$RUNTIME/hub" TORCH_HOME="$RUNTIME/torchhub" XDG_CACHE_HOME="$RUNTIME/cache"
export NCCL_DEBUG=WARN NCCL_IB_DISABLE=1
umask 027
cd "$RT41"
