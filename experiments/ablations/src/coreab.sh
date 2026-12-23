#!/usr/bin/env bash
source src/env.sh
a="$1"; cards="$2"
case "$3" in
  1) s4=4231; s3=4103;;
  2) s4=4537; s3=4407;;
  *) exit 2;;
esac
bash src/trainab.sh "$a" 4 "$s4" "$cards"
bash src/trainab.sh "$a" 3 "$s3" "$cards"
