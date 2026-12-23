#!/usr/bin/env bash
source src/env.sh
gpu=$1
for t in 4 3; do
  if [[ "$t" == 4 ]];then
    seeds=(4231 4537); modes=(no_cost no_kl rho64 rho1024 free g2); epochs=10
  else
    seeds=(4103 4407); modes=(no_cost no_kl no_stream free g2); epochs=5
  fi
  for a in "${modes[@]}";do
    for s in "${seeds[@]}";do
      name="ab_${a}_t${t}_grpo${s}"
      if test -f "weights/$name/done.json";then continue;fi
      extra=(--group 12)
      if test "$a" = "no_kl";then extra=(--beta 0);fi
      if test "$a" = "g2";then extra=(--group 2);fi
      export RT_REWARD="$a"
      echo "$name $(date -u +%FT%TZ)"
      bash src/gpu.sh "$gpu" src/grpoab.py "t${t}_lora${s}" "$name" "$t" --seed "$((s+1100))" --epochs "$epochs" "${extra[@]}" >"logs/$name.log" 2>&1
      tail -1 "logs/$name.log"
    done
  done
done
