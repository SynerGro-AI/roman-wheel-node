#!/bin/bash
# Chained, resumable: dev retrieval -> rv3 dev features -> rv3 judges (J1,J2,J4,J7,J9,J10) -> evaluate -> report.
P=/tmp/rwnvenv/bin/python
cd /workspace/rwn-release/roman-wheel-node/phase3
w() { while pgrep -f "$1" >/dev/null; do sleep 30; done; }
echo "start $(date)"
w "retrieval_lab.py dev"; echo "ranks_dev done $(date)"
w "features_rv3.py train"; echo "rv3 train features done $(date)"
$P -u features_rv3.py train dev > /workspace/rwn-release/p3b_rv3_dev.log 2>&1 &
FPID=$!
w "p3b_judge_loop.sh"     # the train-side loop finishes first (no two writers to one judge cache)
J="J1,J2,J4,J7,J9,J10"
while true; do
  alive=0; kill -0 $FPID 2>/dev/null && alive=1
  for s in 0 1 2 3; do $P judges.py --go --workers 8 --only $J --conds rv3 --shard $s/4 & done
  wait $(jobs -p | grep -v "^$FPID$")
  [ $alive = 0 ] && break
  sleep 90
done
$P judges.py --go --workers 6 --only $J --conds rv3   # final sweep (retries any failures)
$P judges.py --estimate --only $J --conds rv3
echo "judging done $(date)"
$P -u evaluate.py > /workspace/rwn-release/p3b_eval.log 2>&1 && $P report.py > /workspace/rwn-release/p3b_report.log 2>&1
echo "pipeline done rc=$? $(date)"
