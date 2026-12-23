#!/usr/bin/env bash
set -euo pipefail
source src/env.sh
mkdir -p "$RUNTIME"
exec 7>"$RUNTIME/staging.lock"
flock -n 7 || exit 7
mkdir -p "$TMPDIR" "$RUNTIME/hub"
if [ ! -e "$RUNTIME/.bundle" ];then
 test "$(df -Pk /dev/shm|awk 'END {print $4}')" -gt 16400000
 tar -xf "$RT_RUN_DIR/scratch/rt_bundle.tar" -C "$RUNTIME" --no-same-owner --no-same-permissions
 test -f "$RUNTIME/base/weights/merlin/pytorch_model.bin"
 touch "$RUNTIME/.bundle"
fi
cp -p "$RT_RUN_DIR/f2_bayes_grpo/checkpoints/best_fovea_grpo.pt" "$RUNTIME/grpo.pt"
cp -p "$RT_RUN_DIR/../full_20261212T044000Z/stage1_encoder/checkpoints/final/encoder.pt" "$RUNTIME/encoder.pt"
cd "$RUNTIME"
sha256sum grpo.pt encoder.pt base/weights/merlin/pytorch_model.bin
cd "$RT4"
"$PY4" -B - <<'PY'
import torch,numpy,transformers,scipy
import f1_train_neural_fovea_v2_sft_20gpu as v3
print('ok',torch.__version__,torch.version.cuda,torch.cuda.device_count(),numpy.__version__,transformers.__version__)
assert torch.cuda.device_count()==4
PY
echo READY

