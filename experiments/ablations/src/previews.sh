source src/env.sh
gpu=$1
if test ! -s tests/alignment_no_psd/checked.json;then
 bash src/bridgefit.sh "$gpu" no_psd --trial 3 >logs/alignment_trial.log 2>&1 || echo 'CHECK logs/alignment_trial.log'
fi
bash src/assessab.sh "$gpu" 4:4231:reward 4:4537:reward 3:4103:reward 3:4407:reward
