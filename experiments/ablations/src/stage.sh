#!/usr/bin/env bash
source src/env.sh
test -s "$RT_RUN_DIR/scratch/rt_bundle.tar"
test -r "$RT4/guarded/stage/packed/source_train_supervision.npz"
host=$(hostname -s)
mkdir -p "$RUNTIME"
exec 7>"$RUNTIME/staging.lock"
flock -n 7 || exit 7
mkdir -p "$TMPDIR" "$RUNTIME/hub"
if [ ! -e "$RUNTIME/.bundle" ];then
 test "$(df -Pk /dev/shm|awk 'END {print $4}')" -gt 18600000
 tar -xf "$RT_RUN_DIR/scratch/rt_bundle.tar" -C "$RUNTIME" --no-same-owner --no-same-permissions
 test -f "$RUNTIME/base/weights/merlin/pytorch_model.bin"
 touch "$RUNTIME/.bundle"
fi
cp -p "$RT_RUN_DIR/f2_bayes_grpo/checkpoints/best_fovea_grpo.pt" "$RUNTIME/grpo.pt"
cp -p "$RT_RUN_DIR/../full_20261212T044000Z/stage1_encoder/checkpoints/final/encoder.pt" "$RUNTIME/encoder.pt"
(
 cd "$RUNTIME"
 echo '3df95db9d80e2082a810f00351a0ee765cec457f28e2dcfc4669d30d8a1add76  grpo.pt' | sha256sum -c -
 echo '32e46b6bd3a0ecdc8320c648d5cdaea826c4a50d8559b980c214b727fc020ae8  encoder.pt' | sha256sum -c -
 sha256sum grpo.pt encoder.pt base/weights/merlin/pytorch_model.bin > "$RT41/control/$host.sha256"
)
"$PY4" -B - <<'PY'
import os,torch,numpy,transformers,scipy
import f1_train_neural_fovea_v2_sft_20gpu as v3
print('ok',torch.__version__,torch.version.cuda,torch.cuda.device_count(),numpy.__version__,transformers.__version__)
assert torch.cuda.device_count()>=1
PY
nvidia-smi --query-gpu=index,name,memory.total,memory.used,utilization.gpu --format=csv,noheader
echo READY
