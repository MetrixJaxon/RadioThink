#!/usr/bin/env bash
# Sourced from the v4 run directory. Read-only frozen v3 dependencies.
set -euo pipefail
export RT4="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export RT_RUN_DIR="$(cat "$RT4/config/parent_dir.txt")"
export RUNTIME="/dev/shm/$(basename "$RT4")"
export PRE="./env"
export PY4="$PRE/py311/bin/python"
export PATH="$PRE/py311/bin:$PATH"
export LD_LIBRARY_PATH="$PRE/cuda11libs:$PRE/py311/lib:/usr/local/cuda/lib64"
export PYTHONPATH="$RT4/src:$RT4/legacy:$RUNTIME/base/libs:$RUNTIME/env/packages"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export TMPDIR="$RUNTIME/tmp"
export HF_HOME="$RUNTIME/hub" TORCH_HOME="$RUNTIME/torchhub" XDG_CACHE_HOME="$RUNTIME/cache"
umask 027

