#!/usr/bin/env bash
source src/env.sh
cards="$1"; a="$2";shift 2
if test ! -e "weights/alignment_$a/done.json"; then
  bash src/ddp.sh "$cards" src/bridge_align.py "$a" --micro 4 "$@"
fi
