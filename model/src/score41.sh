#!/usr/bin/env bash
source src/env.sh
t=$1
bash src/cpu.sh src/score41.py "$t"
bash src/cpu.sh src/diagnostics41.py "$t"
bash src/cpu.sh tests/independent.py "$t"
