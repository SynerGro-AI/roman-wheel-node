#!/bin/bash
# Phase 3c: run verifier judges. Usage: p3c_judges.sh <judges> <split>
cd /workspace/rwn-release/roman-wheel-node/phase3
for s in 0 1 2 3; do /tmp/rwnvenv/bin/python judges.py --go --workers 8 --only $1 --split $2 --shard $s/4 & done
wait
/tmp/rwnvenv/bin/python judges.py --go --workers 4 --only $1 --split $2      # retry sweep
/tmp/rwnvenv/bin/python judges.py --estimate --only $1 --split $2
echo "p3c judges $1 $2 done $(date)"
