#!/usr/bin/env bash
source src/env.sh
[[ "$(hostname -s)" == node04 ]]
exec "$PY4" -Bu src/finish_batch.py "$@"
