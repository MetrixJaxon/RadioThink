#!/usr/bin/env bash
source src/env.sh
gpus=$1;shift
test -f "$RUNTIME/.bundle"
[[ "$gpus" =~ ^[0-3](,[0-3])*$ ]] || exit 15
# Neither preempt others nor take a card already in compute use.
for n in ${gpus//,/ }; do
 use=$(nvidia-smi -i "$n" --query-gpu=memory.used --format=csv,noheader,nounits)
 contexts=$(nvidia-smi -i "$n" --query-compute-apps=pid --format=csv,noheader,nounits)
 if [ "$use" -gt 450 ] || [ -n "$contexts" ]; then echo "BUSY $n ($use MiB or attached context)" >&2;exit 11; fi
 eval "exec $((n+5))>\"$RUNTIME/gpu$n.lock\""
 flock -n $((n+5)) || exit 12
done
export CUDA_VISIBLE_DEVICES="$gpus"
echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
"$PY4" -Bu "$@"
