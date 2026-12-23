#!/usr/bin/env bash
source src/env.sh
gpu=$1;shift
export RT_STUDY=2
bash src/exclusive9n.sh "$gpu" src/phase_probe.py "$@"
