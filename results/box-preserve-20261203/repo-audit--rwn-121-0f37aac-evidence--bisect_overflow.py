"""R9 bisect: FrozenNode.decide with one source S=10**400 at each commit (git archive exports, PYTHONPATH=<export>/src)."""
import os, subprocess, sys, tempfile
B = "/workspace/rv-0f37aac/bisect"
COMMITS = sys.argv[1:]
PROBE = r'''
import tempfile, os
from roman_wheel_node.shadow import FrozenNode
from roman_wheel_node.policy import load_policy
n = FrozenNode(os.path.join(tempfile.mkdtemp(dir="/workspace/rv-0f37aac"), "t.jsonl"), load_policy())
srcs = list(n.prof.sources)
for a in (1, 0):
    raw = {s: {"S": 0.5, "C": 0.1} for s in srcs}; raw[srcs[-1]] = {"S": 10**400, "C": 0.1}
    try:
        v = n.decide("x.", raw, a); print(f"a={a} {v.outcome} {v.reason}")
    except BaseException as e:
        print(f"a={a} RAISES {type(e).__name__}")
'''
for c in COMMITS:
    p = subprocess.run([sys.executable, "-c", PROBE], capture_output=True, text=True, encoding="utf-8",
                       env=dict(os.environ, PYTHONPATH=f"{B}/{c}/src"), timeout=300)
    out = (p.stdout.strip() or p.stderr.strip().splitlines()[-1]).replace("\n", " | ")
    print(f"{c}: {out}")
