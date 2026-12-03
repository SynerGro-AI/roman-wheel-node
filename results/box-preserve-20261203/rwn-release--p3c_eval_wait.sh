#!/bin/bash
until grep -q "p3c judges J11 dev done" /workspace/rwn-release/p3c_judges.log; do sleep 30; done
cd /workspace/rwn-release/roman-wheel-node/phase3
/tmp/rwnvenv/bin/python -u evaluate.py > /workspace/rwn-release/p3c_eval.log 2>&1 && /tmp/rwnvenv/bin/python report.py > /workspace/rwn-release/p3c_report.log 2>&1
echo "p3c eval done rc=$? $(date)"
