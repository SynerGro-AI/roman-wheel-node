#!/bin/bash
# Phase 4 pipeline after the judge launcher: local features -> local-only shadow runs -> (after judges) panel run.
cd /workspace/rwn-release/roman-wheel-node
PY=/tmp/rwnvenv/bin/python
note() { $PY /workspace/rwn-release/p4_note.py "$@"; }
while pgrep -f phase4/fresh_local.py >/dev/null; do sleep 20; done
note "local features for fresh sets done (phase3/cache/phase4/local.json)"
for p in local local-lite; do
  note "local-only shadow run '$p' started (live models, zero API)"
  env -u XAI_API_KEY $PY -u phase4/run_fresh.py --profile $p > /workspace/rwn-release/p4_shadow_$p.log 2>&1
  note "local-only shadow run '$p' finished rc=$? -> results/phase4/fresh_$p.txt"
done
while pgrep -f p4_run.sh >/dev/null; do sleep 60; done
note "judge run ended: $(tail -1 /workspace/rwn-release/p4_run.log)"
# local features for any fresh item judged after local.json was written are already there (local.json covers all items)
env -u XAI_API_KEY $PY -u phase4/run_fresh.py --profile panel --ds hv_test_unjudged,covidfact > /workspace/rwn-release/p4_shadow_panel.log 2>&1
note "panel (frozen Phase 3e rule, cached judges only) shadow run finished rc=$? -> results/phase4/fresh_panel.txt"
echo "AFTER DONE $(date '+%F %T %Z')"
