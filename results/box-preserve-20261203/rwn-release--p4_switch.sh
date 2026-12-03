#!/bin/bash
# Switch the judge run to p4_run.sh-fast (8x16 workers, 600-item steps) at the step boundary after covidfact 900.
# The fast runner starts first (its first steps are cache hits), then the old runner is killed, so p4_after.sh never
# sees a moment without a judge runner.
cd /workspace/rwn-release
until grep -q "limit 1200" p4_run.log; do
  pgrep -f "^/bin/bash ./p4_run.sh$" >/dev/null || { echo "p4_run.sh ended before switch"; exit 0; }
  sleep 2
done
setsid nohup ./p4_run.sh-fast > p4_run_fast.log 2>&1 < /dev/null &
pkill -f "^/bin/bash ./p4_run.sh$"; pkill -f "fresh_judges.py --ds covidfact --limit 1200"
/tmp/rwnvenv/bin/python p4_note.py "judge run switched to p4_run.sh-fast (8 shards x 16 workers, 600-item steps, log p4_run_fast.log) after covidfact 900; calls in flight at the switch are billed but unrecorded (cents)"
echo "switched $(date '+%F %T %Z')"
