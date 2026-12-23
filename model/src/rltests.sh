#!/usr/bin/env bash
source src/env.sh
echo 'checking both pilot checkpoints'
rc=0
bash src/check_rl.sh "$1" 3 trial3 "$2_3" || rc=1
bash src/check_rl.sh "$1" 4 trial4d "$2_4" || rc=1
exit "$rc"
