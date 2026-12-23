#!/usr/bin/env bash
source src/env.sh
export RT_ABL="$1"
task="$2"; seed="$3"; cards="$4"
test -e "config/ablation_plan.json"
case "$task" in
  3) micro=16; batch=256; epochs=3; rb=48; ge=5;;
  4) micro=8; batch=128; epochs=9; rb=24; ge=10;;
  *) exit 2;;
esac
run="ab4_${RT_ABL}_t${task}_lora${seed}"
out="ab4_${RT_ABL}_t${task}_grpo${seed}"
echo "Controlled arm=$RT_ABL seed=$seed task=$task. UTC $(date -u +%FT%TZ)"
if ! test -f "weights/$run/done.json"; then
  bash src/ddp.sh "$cards" src/fit$task.py "$run" lora --seed "$seed" --micro "$micro" --batch "$batch" --epochs "$epochs" "${@:5}"
fi
echo "SFT complete $(date -u +%FT%TZ)"
if ! test -e "artifacts/roll/$run/complete.json";then
  bash src/rollgroup.sh "$run" "$task" "$rb" "$cards"
fi
echo "All observations measured $(date -u +%FT%TZ)"
if ! test -f "weights/$out/done.json";then
  bash src/gpu.sh "${cards%%,*}" src/grpo41.py "$run" "$out" "$task" --seed "$((seed+1100))" --epochs "$ge"
fi
echo "Done $out $(date -u +%FT%TZ)"
