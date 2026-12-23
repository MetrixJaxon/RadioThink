#!/usr/bin/env bash
source src/env.sh
gpu=$1;t=$2;seed=$3
test -s tests/check_allocation.json
sha256sum --check --status control/supplement.sha256
bash src/gpu.sh "$gpu" src/paired41.py "$t" "$seed"
bash src/cpu.sh tests/check_pg.py "t${t}_lora$seed" "$t" --paired
