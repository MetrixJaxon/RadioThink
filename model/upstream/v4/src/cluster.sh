#!/usr/bin/env bash
# Synchronous fan-out from the existing node04 coordinator. No scheduler, polling daemon, or remote code installation.
set -euo pipefail
test "$(hostname -s)" = node04
root="$(pwd -P)"
[[ "$root" =~ ^./workspace_data/RadioThink_Full_v1/radiothink_v4_[A-Za-z0-9_-]+$ ]]
test -s "$root/src/worker_step.sh"
step="${1:-check}"
case "$step" in
  check) command="cd $root && test -r config/parent_dir.txt && hostname -s && nvidia-smi --query-gpu=name --format=csv,noheader | sort | uniq -c";;
  prepare|extract|fit|stress|fit_b|wide|inputs|edge|eval_edge|challenge|session|fresh)
     test ! -e replication/results/metrics.json
     command="cd $root && umask 027 && bash src/worker_step.sh $step";;
  *) echo 'Use check or a documented training stage' >&2;exit 8;;
esac
ids=()
for h in node02 node04 node06 node08 node09 node10;do
  ssh -T -n -o UserKnownHostsFile=/root/.ssh/known_hosts -o StrictHostKeyChecking=yes -o BatchMode=yes -o ConnectTimeout=12 -o ServerAliveInterval=20 "$h" "$command" &
  ids+=("$!")
done
rc=0
for id in "${ids[@]}";do wait "$id" || rc=1;done
exit "$rc"
