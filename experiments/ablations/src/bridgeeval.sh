source src/env.sh
gpu="$1"; shift
for a in "$@";do
 if ! test -f "result/align/$a/done.json";then
   bash src/gpu.sh "$gpu" src/bridge_eval.py "$a" --batch 64
 fi
done
