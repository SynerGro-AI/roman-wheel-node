#!/bin/bash
# Phase 3d judge batches, most valuable first; each batch in 4 parallel shards x 12 workers (one shared, process-safe ledger).
# Stops on the spend cap (rc 2) or a billing/credit/auth error (rc 3).
cd /workspace/rwn-release/roman-wheel-node/phase3
PY=/tmp/rwnvenv/bin/python
step() {
  echo "=== $(date '+%F %T %Z') $*"; $PY s2_judges.py "$@" | tail -1
  pids=(); for s in 0 1 2 3; do $PY s2_judges.py "$@" --go --workers 12 --shard $s/4 > /workspace/rwn-release/p3d_shard$s.log 2>&1 & pids+=($!); done
  worst=0; for p in "${pids[@]}"; do wait $p; rc=$?; [ $rc -gt $worst ] && worst=$rc; done
  grep -h "STOP\|finished" /workspace/rwn-release/p3d_shard*.log; echo "rc=$worst"
  if [ $worst -ge 2 ]; then echo "STOPPED rc=$worst $(date '+%F %T %Z')"; exit $worst; fi
}
step --ds scifact_train350 --judges J10
step --ds scifact_train_unused
step --ds healthver_train
step --ds climatefever
for n in 300 600 900 1200 1500 1823; do step --ds healthver_test --limit $n; done
step --ds scifact_dev --judges J10
echo "ALL DONE $(date '+%F %T %Z')"
