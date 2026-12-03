#!/bin/bash
# Phase 3d judge batches (resume #3, after box restart ~03:29 killed the run). Same steps/caps/billing stop as p3d_run.sh; adds a stall guard:
# if the spend ledger has no writes for 12 min while shards run, kill them and rerun the step (cache keeps progress).
cd /workspace/rwn-release/roman-wheel-node/phase3
PY=/tmp/rwnvenv/bin/python
LEDGER=cache/spend.jsonl
step() {
  for try in 1 2 3 4 5; do
    echo "=== $(date '+%F %T %Z') $* (try $try)"; $PY s2_judges.py "$@" | tail -1
    pids=(); for s in 0 1 2 3; do $PY s2_judges.py "$@" --go --workers 12 --shard $s/4 > /workspace/rwn-release/p3d_shard$s.log 2>&1 & pids+=($!); done
    stalled=0
    while kill -0 "${pids[@]}" 2>/dev/null || jobs -r | grep -q .; do
      alive=0; for p in "${pids[@]}"; do kill -0 $p 2>/dev/null && alive=1; done; [ $alive = 0 ] && break
      sleep 30
      age=$(( $(date +%s) - $(stat -c %Y $LEDGER) ))
      if [ $age -gt 720 ]; then echo "stall guard: ledger idle ${age}s, killing shards $(date '+%F %T %Z')"; kill "${pids[@]}" 2>/dev/null; stalled=1; fi
    done
    worst=0; for p in "${pids[@]}"; do wait $p; rc=$?; [ $rc -gt $worst ] && worst=$rc; done
    grep -h "STOP\|finished" /workspace/rwn-release/p3d_shard*.log; echo "rc=$worst stalled=$stalled"
    if [ $stalled = 0 ] && [ $worst -ge 2 ]; then echo "STOPPED rc=$worst $(date '+%F %T %Z')"; exit $worst; fi
    [ $stalled = 0 ] && return 0
  done
  echo "STOPPED: step $* stalled 5 times $(date '+%F %T %Z')"; exit 4
}
step --ds climatefever
for n in 300 600 900 1200 1500 1823; do step --ds healthver_test --limit $n; done
step --ds scifact_dev --judges J10
echo "ALL DONE $(date '+%F %T %Z')"
