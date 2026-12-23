#!/usr/bin/env bash
# Sequential train→generate in a single process slot. Each run uses the same microbatch and GPU count.
source src/env.sh
gpu="$1"; export RT_STUDY="$2"; shift 2
[[ "$gpu" =~ ^[0123]$ ]]
case "$RT_STUDY" in
 1) prefix="alignment_";dest="align";;
 2) prefix="alignment_r2_";dest="align2";;
 *) exit 2;;
esac
for arm in "$@";do
 case "$arm" in no_time|no_rf) :;; *) exit 2;; esac
 if ! test -e "weights/$prefix$arm/done.json"; then
   if test -f "weights/$prefix$arm/recovery.pt"; then
     bash src/ddp.sh "$gpu" src/context_fit.py "$arm" --micro 4 --resume
   else
     bash src/ddp.sh "$gpu" src/context_fit.py "$arm" --micro 4
   fi
 fi
 if ! test -e "result/$dest/$arm/done.json";then
   bash src/gpu.sh "$gpu" src/context_eval.py "$arm" --batch 64
 fi
done
