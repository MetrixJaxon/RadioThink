#!/usr/bin/env bash
source src/env.sh
gpu="$1";export RT_STUDY="$2";arm="$3"
case "$RT_STUDY" in
 1) prefix=alignment_;dest=align;;
 2) prefix=alignment_r2_;dest=align2;;
 *) exit 2;;
esac
case "$arm" in
 no_time|no_rf) fit=context_fit;pred=context_eval;;
 full|feat_psd|feat_cyc|feat_both|no_psd|no_cyc|no_spectra) fit=bridge_align;pred=bridge_eval;;
 *) exit 2;;
esac
test -f "$RUNTIME/.bundle"
if ! test -e "weights/$prefix$arm/done.json";then
 if test -f "weights/$prefix$arm/recovery.pt";then
  bash src/exclusive9n.sh "$gpu" "src/$fit.py" "$arm" --micro 4 --resume
 else
  bash src/exclusive9n.sh "$gpu" "src/$fit.py" "$arm" --micro 4
 fi
fi
if ! test -e "result/$dest/$arm/done.json";then
 bash src/exclusive9n.sh "$gpu" "src/$pred.py" "$arm" --batch 64
fi
