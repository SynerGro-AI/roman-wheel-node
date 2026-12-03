#!/bin/bash
# After the panel eval: refresh the summary table, commit aggregates only, push phase4-shadow, refresh the PR body.
cd /workspace/rwn-release/roman-wheel-node
PY=/tmp/rwnvenv/bin/python
while pgrep -f p4_after.sh >/dev/null; do sleep 60; done
$PY phase4/summary.py > /dev/null
if [ -f results/phase4/fresh_panel.json ] && ! grep -q '"claim"' results/phase4/fresh_panel.json; then
  git add results/phase4/ && git commit -q -m "Phase 4: fresh-set results for the frozen Phase 3e panel rule (aggregates only)" && git push -q
  $PY /workspace/rwn-release/p4_pr_body.py > /dev/null
  $PY /workspace/rwn-release/p4_note.py "panel results committed $(git log --oneline -1 | cut -c1-7), pushed to phase4-shadow, PR #4 body updated. PHASE 4 RUN COMPLETE."
else
  $PY /workspace/rwn-release/p4_note.py "panel results missing or failed the aggregate-only check: nothing committed (see p4_shadow_panel.log)"
fi
echo "FINISH DONE $(date '+%F %T %Z')"
