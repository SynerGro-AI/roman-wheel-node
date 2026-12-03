#!/bin/bash
# Phase 4 local-only (free, zero API) shadow runs on the fresh sets: primary 'local', then diagnostic 'local-lite'.
cd /workspace/rwn-release/roman-wheel-node
for p in local local-lite; do
  echo "=== $(date '+%F %T %Z') shadow run profile $p"
  env -u XAI_API_KEY /tmp/rwnvenv/bin/python phase4/run_fresh.py --profile $p 2>&1 | grep -v -i "warn\|Loading weights"
  echo "- $(date '+%F %T %Z'): local-only shadow run '$p' finished (rc=${PIPESTATUS[0]}); results/phase4/fresh_$p.txt" >> /workspace/rwn-release/p4_STATUS.md
done
echo "LOCAL DONE $(date '+%F %T %Z')"
