#!/bin/bash
until grep -q "p3c judges J11 train done" /workspace/rwn-release/p3c_judges.log; do sleep 20; done
cd /workspace/rwn-release/roman-wheel-node/phase3 && /tmp/rwnvenv/bin/python -u p3c_select.py
