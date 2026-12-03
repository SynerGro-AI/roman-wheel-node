#!/bin/bash
# Re-judge rv3 evidence incrementally as features_rv3.py writes claims. Stops when no feature process remains and a pass finds nothing.
cd /workspace/rwn-release/roman-wheel-node/phase3
while true; do
  alive=$(pgrep -f "features_rv3.py" | wc -l)
  /tmp/rwnvenv/bin/python judges.py --go --workers 6 --only J2,J4,J7,J9,J10 --conds rv3 --shard 0/2 &
  /tmp/rwnvenv/bin/python judges.py --go --workers 6 --only J2,J4,J7,J9,J10 --conds rv3 --shard 1/2 &
  wait
  if [ "$alive" = "0" ]; then echo "loop done $(date)"; break; fi
  sleep 90
done
