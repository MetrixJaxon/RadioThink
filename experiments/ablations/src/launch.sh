#!/usr/bin/env bash
# Direct SSH layout used by this cluster. One owned, idempotently named launch per experiment.
set -euo pipefail
umask 027
here="$(cd "$(dirname "$0")/.." && pwd -P)"
cd "$here"
[[ "$here" =~ ^./workspace_data/RadioThink_Full_v1/radiothink_v4ab_[A-Za-z0-9_-]+$ ]]
if [ "$1" = '--local' ]; then
 shift; label=$1; shift
 test -d "control/$label"
 echo "$$" > "control/$label/pid"
 trap 'echo $? > "control/$label/exit"' EXIT
 hostname -s; date -u
 bash "$@"
 date -u
 exit
fi
node="$1";label="$2";shift 2
[[ "$node" =~ ^node(01|02|04|06|08|09|10)$ ]]
[[ "$label" =~ ^[a-zA-Z0-9_.-]+$ ]]
[[ "$1" =~ ^src/[a-z0-9_]+.sh$ ]]
test -s "$1"
opts=(-T -n -o UserKnownHostsFile=/root/.ssh/known_hosts -o StrictHostKeyChecking=yes -o BatchMode=yes -o ConnectTimeout=10 -o ServerAliveInterval=20)
printf -v command '%q ' bash src/launch.sh --local "$label" "$@"
ssh "${opts[@]}" "$node" "set -e; umask 027; cd $here; mkdir control/$label; hostname -s > control/$label/node; nohup setsid $command </dev/null >logs/$label.log 2>&1 & echo Launched $node/$label"
