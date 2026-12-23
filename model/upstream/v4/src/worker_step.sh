#!/usr/bin/env bash
# Run one finite stage on the current host, from the root of a fresh shared run.
set -euo pipefail
h=$(hostname -s)
case "$h" in node02|node04|node06|node08|node09|node10) ;; *) exit 8;; esac
test -s config/parent_dir.txt
if [[ -f replication/results/metrics.json ]];then
  echo 'Completed experiment. Prepare a new sibling with src/new_run.py.' >&2;exit 8
fi
case "$1" in
  prepare) bash src/prepare.sh >"logs/prep_$h.log" 2>&1;grep -q ^READY "logs/prep_$h.log";;
  extract) bash src/start_extract.sh;;
  fit) bash src/start_readers.sh;;
  stress) bash src/start_stress.sh;;
  fit_b) bash src/readers_b.sh;;
  wide) if [[ "$h" != node04 ]];then bash src/start_t4.sh;fi;;
  inputs)
    case "$h" in node02) t=source_train;;node04) t=sim_train;;node06) t=stress_train;;node08) t=source_dev;;node09) t=sim_dev;;node10) t=stress_dev;;esac
    source src/env.sh
    CPU4=24 "$PY4" -Bu src/edge_data.py "$t" >"logs/edge_inputs_$t.log" 2>&1;;
  edge) bash src/edge_fit.sh;;
  eval_edge) bash src/edge_test.sh;;
  challenge) case "$h" in node02|node06|node08|node09) bash src/challenge_run.sh;;esac;;
  session) case "$h" in node02|node06|node08|node10) bash src/session_run.sh;;esac;;
  fresh) case "$h" in node02|node06|node08|node10) bash src/fresh_run.sh;;esac;;
  *) echo 'Invalid worker stage' >&2;exit 8;;
esac

