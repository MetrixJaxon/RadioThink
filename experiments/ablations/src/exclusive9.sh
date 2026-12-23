#!/usr/bin/env bash
# Use the bus address and the live UUID for the healthy single card only.
source src/env.sh
[[ "$(hostname -s)" == node09 ]]
test -f "$RUNTIME/.bundle"
n=$1;shift
case "$n" in
  0) bus=1A;;
  2) bus=3D;;
  3) bus=41;;
  *) exit 15;;
esac
exec 8>"$RUNTIME/gpu$n.lock"
flock -n 8 || exit 12
query=$(timeout -k 10 290 nvidia-smi -i "$n" --query-gpu=index,pci.bus_id,uuid,memory.used --format=csv,noheader,nounits)
IFS=',' read -r g pci card mib <<< "$query"
card=${card// /}
[[ $g == "$n" && $pci == *":${bus}:00.0" && $card == GPU-* ]]
[[ $mib =~ ^[[:space:]]*[0-9]+$ ]] 
ctx=$(timeout -k 10 290 nvidia-smi -i "$card" --query-compute-apps=pid --format=csv,noheader,nounits)
if [ "$mib" -gt 450 ] || [ -n "$ctx" ];then echo "BUSY card $n" >&2;exit 11;fi
echo "Dedicated device $n PCI $bus"
export CUDA_VISIBLE_DEVICES="$card"
export RT_PCI="$bus"
"$PY4" -Bu src/guard9.py "$@"
