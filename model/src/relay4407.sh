#!/usr/bin/env bash
# One-time recovery for the failed node09 validation. If the short waiting
# job times out before an available card, take over only when it has exited.
source src/env.sh
test "$(hostname -s)" = "node10"
test "$(cat control/recover4407b/node)" = "$(hostname -s)"
for i in {1..720};do
  if test -s control/recover4407b/exit;then break;fi
  if test -s weights/t3_frozen4407/sync.json;then echo "Predecessor already training";exit 0;fi
  sleep 1
done
test -s control/recover4407b/exit
result=$(cat control/recover4407b/exit)
if [ "$result" = "0" ];then exit 0;fi
test "$result" = 1
test ! -e weights/t3_frozen4407/meta.json
test ! -e weights/t3_frozen4407/done.json
test "$(sha256sum weights/t3_frozen4407/last.pt | cut -d' ' -f1)" = '4d13385d63a332f19cf8788b62f706e36de7cd23f20a47501e65f7917f1f1792'
echo "Previous 480 s lock wait expired. Retrying this same host once."
exec bash src/after41.sh t3_lora4103 t3_lora4103 0 src/ddp.sh 0,1,2,3 src/fit3.py t3_frozen4407 frozen --micro 16 --seed 4407 --resume
