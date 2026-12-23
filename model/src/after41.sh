#!/usr/bin/env bash
# Continue an experiment with a new fit on cards released by the specified local predecessor.
source src/env.sh
label=$1;completed=$2;gpu=$3;shift 3
[[ "$label" =~ ^[0-9a-zA-Z_]+$ ]] && [[ "$completed" =~ ^t[34]_[a-z]+[0-9]+$ ]] || exit 88
[[ "$gpu" =~ ^[0-3]$ ]] || exit 89
test "$(cat "control/$label/node")" = "$(hostname -s)"
test -f "$RUNTIME/gpu$gpu.lock"
flock -w 480 "$RUNTIME/gpu$gpu.lock" true
test -s "weights/$completed/done.json"
[[ "$1" == 'src/ddp.sh' || "$1" == 'src/gpu.sh' || "$1" == 'src/paired41.sh' ]] || exit 91
exec bash "$@"
