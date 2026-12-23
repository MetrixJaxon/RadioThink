#!/usr/bin/env bash
source src/env.sh
[[ "$(hostname -s)" =~ ^node(01|02|03|04|06|08|10)$ ]]
c="$1";shift
case "$c" in
 four) bash src/ddp.sh 0,1,2,3 src/study_flow.py group "$@";;
 0|1|2|3) bash src/gpu.sh "$c" src/study_flow.py policy "$@";;
 *) exit 2;;
esac
