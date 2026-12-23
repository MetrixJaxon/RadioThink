#!/usr/bin/env bash
source src/env.sh
mkdir -p "$XDG_CACHE_HOME/torch/kernels"
export NCCL_SOCKET_IFNAME=lo
export GLOO_SOCKET_IFNAME=lo
gpus="$1";shift
IFS=',' read -ra cards <<< "$gpus"
exec bash src/gpu.sh "$gpus" -m torch.distributed.run --standalone --nnodes 1 --nproc-per-node "${#cards[@]}" "$@"
