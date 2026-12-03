#!/bin/bash
# Phase 4 fresh-set judge run (paid, user-approved: cap $320 total, stop at $315). Frozen Phase 3d panel, no re-tuning.
# Order: HealthVer test pairs left unjudged in 3d, then COVID-Fact in fixed hashed order, until the cap.
# Resume: rerun this script; the judge caches keep progress. Stall guard: ledger idle 12 min -> kill shards, retry step.
# Billing/credit/auth error from xAI -> exit 3 (user must top up xAI). Never prints the key.
cd /workspace/rwn-release/roman-wheel-node
PY=/tmp/rwnvenv/bin/python
LEDGER=phase3/cache/spend.jsonl
ST=/workspace/rwn-release/p4_STATUS.md
status() { spent=$($PY -c "import json;print(round(sum(json.loads(l)['usd'] for l in open('$LEDGER') if l.strip()),2))"); 
  sed -i "/^## judge run/,\$d" $ST 2>/dev/null; printf "## judge run (p4_run.sh)\n- %s: %s\n- spend so far: \$%s of \$320 cap (runner stops at \$315)\n" "$(date '+%F %T %Z')" "$1" "$spent" >> $ST; }
step() {
  for try in 1 2 3 4 5; do
    echo "=== $(date '+%F %T %Z') $* (try $try)"; status "running $* (try $try)"
    $PY phase4/fresh_judges.py "$@" | tail -1
    pids=(); for s in 0 1 2 3; do $PY phase4/fresh_judges.py "$@" --go --workers 12 --shard $s/4 > /workspace/rwn-release/p4_shard$s.log 2>&1 & pids+=($!); done
    stalled=0
    while :; do
      alive=0; for p in "${pids[@]}"; do kill -0 $p 2>/dev/null && alive=1; done; [ $alive = 0 ] && break
      sleep 30
      age=$(( $(date +%s) - $(stat -c %Y $LEDGER) ))
      if [ $age -gt 720 ]; then echo "stall guard: ledger idle ${age}s, killing shards $(date '+%F %T %Z')"; kill "${pids[@]}" 2>/dev/null; stalled=1; fi
    done
    worst=0; for p in "${pids[@]}"; do wait $p; rc=$?; [ $rc -gt $worst ] && worst=$rc; done
    grep -h "STOP\|finished" /workspace/rwn-release/p4_shard*.log; echo "rc=$worst stalled=$stalled"
    if [ $stalled = 0 ] && [ $worst = 3 ]; then status "STOPPED: xAI billing/credit/auth error on $* - user must top up xAI, then rerun p4_run.sh"; echo BILLING_STOP; exit 3; fi
    if [ $stalled = 0 ] && [ $worst = 2 ]; then status "CAP REACHED during $* (stopped at \$315) - judge run complete"; echo "CAP_STOP $(date '+%F %T %Z')"; exit 2; fi
    [ $stalled = 0 ] && return 0
  done
  status "STOPPED: step $* stalled 5 times"; exit 4
}
step --ds hv_test_unjudged
for n in 300 600 900 1200 1500 1800 2100 2400 2700 3000 3300 3600 4086; do step --ds covidfact --limit $n; done
status "ALL DONE (every fresh HealthVer-test and COVID-Fact pair judged)"
echo "ALL DONE $(date '+%F %T %Z')"
