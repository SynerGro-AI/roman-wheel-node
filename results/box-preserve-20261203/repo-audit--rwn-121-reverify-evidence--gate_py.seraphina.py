#!/usr/bin/env python3
"""Python merge gate: fresh clone + venv -> pytest -W error -rs, ruff, encoding check, diff grep."""
import argparse
import os
import re
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gatelib import *

_ARG = r"(?:[^()]|\((?:[^()]|\([^()]*\))*\))"  # one char, or a (...) group nested up to 2 deep
PY_RULES = [
    ("random", r"\brandom\.|\bimport random\b|Math\.random", None),
    ("mock/fake", r"\b(mock|Mock|MagicMock|monkeypatch|fake|Fake)", None),
    ("except-pass", r"except\s*(Exception\s*)?(as \w+\s*)?:\s*pass\b|^\s*except\s*:\s*$", None),
    # _ARG lets the lookaheads see past nested calls such as open(os.path.join(a, b), encoding=...); the old
    # [^)]* stopped at the first ")" and flagged those. Checked: still catches all 137 real violations at rwn 9dcdb4f.
    ("open-no-encoding", r"(?<![\w.])open\((?!" + _ARG + r"*?encoding=)(?!" + _ARG + r"*?['\"][rwax+]*b[rwax+]*['\"])", r"\.py$"),
    ("pytest-skip", r"pytest\.skip|mark\.skip|skipif|unittest\.skip", None),
]

def parse_pytest(out):
    c = {}
    m = re.findall(r"^=*\s*(\d+ \w+.*?) in [\d.]+s", out, re.MULTILINE)
    if m:
        for n, k in re.findall(r"(\d+) (\w+)", m[-1]):
            c[k] = int(n)
    return c

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("repo"); ap.add_argument("commit")
    ap.add_argument("--base"); ap.add_argument("--keep", action="store_true")
    ap.add_argument("--timeout", type=int, default=3600)
    ap.add_argument("--pytest-args", default="", help="extra args, e.g. 'tests/'")
    a = ap.parse_args()
    missing = [t for t in ("python3", "git", "ruff") if not tool(t)]
    free = check_disk(need_gb=1)
    d, head = clone(a.repo, a.commit, "gate-py-")
    venv = d + "-venv"; steps = []; T = a.timeout
    try:
        rc, out, s = run([sys.executable, "-m", "venv", venv]); steps.append(step("venv", rc, out, s))
        py = os.path.join(venv, "bin", "python")
        run([py, "-m", "pip", "install", "-q", "--upgrade", "pip"], d, None, T)
        has_pyproj = os.path.exists(os.path.join(d, "pyproject.toml")) or os.path.exists(os.path.join(d, "setup.py"))
        if has_pyproj:
            rc, out, s = run([py, "-m", "pip", "install", "-q", "-e", ".[test]"], d, None, T)
            if rc:  # no [test] extra
                rc, out, s = run([py, "-m", "pip", "install", "-q", "-e", "."], d, None, T)
            steps.append(step("pip install -e", rc, out, s))
        for req in ("requirements.txt", "requirements-dev.txt", "requirements-test.txt"):
            if os.path.exists(os.path.join(d, req)):
                steps.append(step(f"pip -r {req}", *run([py, "-m", "pip", "install", "-q", "-r", req], d, None, T)))
        run([py, "-m", "pip", "install", "-q", "pytest"], d, None, T)
        pargs = a.pytest_args.split()
        rc, out, s = run([py, "-m", "pytest", "-W", "error", "-rs", "-q", *pargs], d, None, T)
        c = parse_pytest(out)
        findings = []
        for line in out.splitlines():
            if line.startswith("SKIPPED"):
                findings.append({"rule": "pytest-skip-at-runtime", "text": line[:200]})
        steps.append(step("pytest -W error", rc, out, s, " ".join(f"{v} {k}" for k, v in c.items())))
        env = dict(os.environ, PYTHONWARNDEFAULTENCODING="1")
        rc, out, s = run([py, "-X", "warn_default_encoding", "-W", "error::EncodingWarning", "-m", "pytest", "-q", "-p", "no:cacheprovider", *pargs], d, env, T)
        steps.append(step("encoding check", rc, out, s, " ".join(f"{v} {k}" for k, v in parse_pytest(out).items())))
        if tool("ruff"):
            steps.append(step("ruff check", *run(["ruff", "check", "."], d, None, T)))
        if a.base:
            findings += diff_grep(d, a.base, head, PY_RULES)
        else:
            steps.append({"name": "diff grep", "ok": True, "rc": 0, "secs": 0, "detail": "skipped: no --base given"})
        summary = {"gate": "python", "repo": a.repo, "commit": head, "base": a.base, "free_gb": free,
                   "tests": c, "missing_tools": missing, "clone": d if a.keep else None}
        return emit(summary, steps, findings)
    finally:
        if not a.keep:
            shutil.rmtree(d, ignore_errors=True); shutil.rmtree(venv, ignore_errors=True)

if __name__ == "__main__":
    sys.exit(main())
