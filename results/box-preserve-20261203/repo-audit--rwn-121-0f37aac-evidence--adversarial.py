"""Adversarial checks for roman-wheel-node 1.2.1 R9-R11 + CR-only (run with the clone venv python, cwd = clone)."""
import json, math, os, random, subprocess, sys, tempfile
from decimal import Decimal
from fractions import Fraction
PY = sys.executable
T = tempfile.mkdtemp(prefix="rv-adv-", dir="/workspace/rv-0f37aac")
res = []
def rec(name, ok, detail):
    res.append((name, "OK" if ok else "BUG", detail)); print(("OK " if ok else "BUG"), name, "|", str(detail)[:260].replace("\n", " / "))
def shadow(stdin, *args, shell_suffix=None):
    cmd = [PY, "-m", "roman_wheel_node.shadow", "--log-dir", os.path.join(T, "d"), *args]
    if shell_suffix:
        p = subprocess.run(["/bin/bash", "-c", 'exec "$@" ' + shell_suffix, "sh", *cmd], capture_output=True, timeout=120)
    else:
        p = subprocess.run(cmd, input=stdin, capture_output=True, timeout=120)
    return p.returncode, p.stdout.decode("utf-8", "replace"), p.stderr.decode("utf-8", "replace")
def usage(rc, err, *need):
    return rc == 2 and "Traceback" not in err and all(n in err for n in need)

# ---------------- 1. R9 ok() fails closed ----------------
from roman_wheel_node.shadow import ShadowRunner, FrozenNode
class RaiseRT:
    def __float__(self): raise RuntimeError("no")
class RaiseOverflow:
    def __float__(self): raise OverflowError("no")
class RetStr:
    def __float__(self): return "0.5"
class Recurse:
    def __float__(self): return float(self)
class Flaky:  # converts once (ok() path), raises next time
    n = 0
    def __float__(self):
        Flaky.n += 1
        if Flaky.n % 2: raise ValueError("first")
        return 0.5
class BadMap(dict):
    def __getitem__(self, k): raise RuntimeError("getitem")
nested = {"S": 0.5}
for _ in range(50): nested = {"S": nested}
cases = {
    "10**400": 10**400, "-10**400": -(10**400), "__float__ raises RuntimeError": RaiseRT(),
    "__float__ raises OverflowError": RaiseOverflow(), "__float__ returns str": RetStr(), "__float__ recursion": Recurse(),
    "nan": float("nan"), "inf": float("inf"), "-inf": float("-inf"), "True": True, "False": False,
    "huge str '9'*100000": "9" * 100000, "str '1e999'": "1e999", "str 'abc'": "abc", "str '0.5'": "0.5",
    "nested {S:{S:..}} x50": nested, "list [0.5]": [0.5], "dict {}": {}, "None": None, "complex": 1j,
    "Decimal 1e400": Decimal("1e400"), "Fraction 10**400": Fraction(10**400), "bytes": b"0.5", "2.0": 2.0, "-0.0": -0.0,
}
# what decide must produce: score usable in [0,1] (calibrate accepts it) -> normal decision; else malformed_score
for k, s in cases.items():
    raw = {"overlap": {"S": 0.9}, "nli2": {"S": s, "C": 0.1}}
    r = ShadowRunner(os.path.join(T, "o" + str(abs(hash(k)))), sources=lambda c, e, raw=raw: raw, trusted_units=["x."])
    try:
        v = r.observe("x.", ["x."])
        d1 = r.node.decide("x.", raw, 1); d0 = r.node.decide("x.", raw, 0)
    except BaseException as e:
        rec(f"R9 S={k}", False, f"RAISES {type(e).__name__}: {e!s:.100}"); continue
    try:
        x = float(s); usable = math.isfinite(x) and 0 <= x <= 1
    except Exception:
        usable = False
    if usable:
        ok = r.errors == 0 and d0.outcome == "BLOCK" and not v.reason.startswith("error:")
    else:
        ok = (v.outcome, r.errors, d1.outcome, d0.outcome) == ("NOT_SURE", 0, "NOT_SURE", "BLOCK") and \
             d1.reason.startswith("error:")
    rec(f"R9 S={k}", ok, f"observe={v.outcome}/{v.reason} errors={r.errors} decide(a=1)={d1.outcome}/{d1.reason} decide(a=0)={d0.outcome}/{d0.reason} usable={usable}")
# whole entry not a mapping / mapping that raises
for k, ent in {"entry=BadMap": BadMap(S=0.5), "entry=10**400": 10**400, "entry=list": [10**400]}.items():
    raw = {"overlap": {"S": 0.9}, "nli2": ent}
    n = FrozenNode(os.path.join(T, "fn" + str(abs(hash(k))) + ".jsonl"), None)
    try:
        d1 = n.decide("x.", raw, 1); d0 = n.decide("x.", raw, 0)
        rec(f"R9 {k}", (d1.outcome, d0.outcome) == ("NOT_SURE", "BLOCK"), f"{d1.outcome}/{d1.reason} {d0.outcome}")
    except BaseException as e:
        rec(f"R9 {k}", False, f"RAISES {type(e).__name__}")
# fuzz: random JSON-ish S values
rnd = random.Random(20261024)  # fuzz input generator only (audit harness, not package code)
def rval(d=0):
    t = rnd.randrange(9)
    if d > 3 or t == 0: return rnd.choice([0, 1, -1, 10**rnd.randrange(300, 2000), -(10**rnd.randrange(300, 2000)), 0.5, 1e308, -1e308, 5e-324])
    if t == 1: return rnd.random() * rnd.choice([1, 1e300, -1])
    if t == 2: return rnd.choice(["nan", "inf", "-inf", "1e9999", "0x10", "", " 0.5 ", "\ud800", "9" * rnd.randrange(1, 5000)])
    if t == 3: return [rval(d + 1) for _ in range(rnd.randrange(3))]
    if t == 4: return {rnd.choice(["S", "C", "x"]): rval(d + 1)}
    if t == 5: return rnd.choice([True, False, None])
    if t == 6: return float(rnd.choice(["nan", "inf", "-inf"]))
    return rnd.choice([RaiseRT(), RetStr(), Decimal("1e500"), Fraction(1, 3), 1j])
n = FrozenNode(os.path.join(T, "fuzz.jsonl"), None); bad = []
for i in range(3000):
    s = rval(); raw = {"overlap": {"S": 0.9}, "nli2": {"S": s, "C": 0.1}}
    for a in (1, 0):
        try:
            v = n.decide("x.", raw, a)
            if a == 0 and v.outcome != "BLOCK": bad.append((repr(s)[:60], a, v.outcome))
        except BaseException as e:
            bad.append((repr(s)[:60], a, type(e).__name__))
rec("R9 fuzz 3000 random S values x a in {1,0}: never raises, a=0 always BLOCK", not bad, bad[:5])

# ---------------- 2. R10 closed / unreadable stdin ----------------
rc, out, err = shadow(None, "-", shell_suffix="0<&-")
rec("R10 stdin closed (0<&-)", usage(rc, err, "stdin is closed"), f"rc={rc} {err[-200:]}")
rc, out, err = shadow(None, "-", shell_suffix="< /workspace/rv-0f37aac")
rec("R10 stdin is a directory", usage(rc, err, "cannot read stdin"), f"rc={rc} {err[-200:]}")
rc, out, err = shadow(None, "-", shell_suffix="0>/workspace/rv-0f37aac/wonly.txt")
rec("R10 stdin opened write-only (EBADF on read)", usage(rc, err, "cannot read stdin"), f"rc={rc} {err[-200:]}")
rc, out, err = shadow(None, "-", shell_suffix="< /dev/null")
rec("R10 stdin /dev/null (empty, rc 0)", rc == 0 and "Traceback" not in err, f"rc={rc}")
# fd 0 closed after Python starts: run module in-process with fd 0 closed via os.close
code = "import os,sys; os.close(0); sys.argv=['shadow','--log-dir','%s','-']; import runpy; runpy.run_module('roman_wheel_node.shadow', run_name='__main__')" % os.path.join(T, "d2")
p = subprocess.run([PY, "-c", code], input=b"", capture_output=True, timeout=60); e = p.stderr.decode("utf-8", "replace")
rec("R10 fd 0 closed after start (EBADF)", usage(p.returncode, e, "cannot read stdin"), f"rc={p.returncode} {e[-200:]}")
code = "import sys; sys.stdin.close(); sys.argv=['shadow','--log-dir','%s','-']; import runpy; runpy.run_module('roman_wheel_node.shadow', run_name='__main__')" % os.path.join(T, "d3")
p = subprocess.run([PY, "-c", code], input=b"", capture_output=True, timeout=60); e = p.stderr.decode("utf-8", "replace")
rec("R10 sys.stdin object closed (ValueError)", usage(p.returncode, e, "cannot read stdin"), f"rc={p.returncode} {e[-200:]}")

# ---------------- 3. R11 surrogates ----------------
corpus_ok = os.path.join(T, "corpus_ok.jsonl"); open(corpus_ok, "w", encoding="utf-8").write('{"doc_id": "1", "sentences": ["x."]}\n')
def three_ways(line_bytes, lineno_in_stdin):
    rc1, _, e1 = shadow(line_bytes, "-")
    f = os.path.join(T, "claims.jsonl"); open(f, "wb").write(line_bytes); rc2, _, e2 = shadow(b"", f)
    c = os.path.join(T, "corp.jsonl"); open(c, "wb").write(line_bytes); rc3, _, e3 = shadow(b'{"claim": "a."}\n', "--corpus", c, "-")
    return (rc1, e1), (rc2, e2), (rc3, e3)
cps = [0xD800, 0xDBFF, 0xDC00, 0xDFFF, 0xDABC]
for cp in cps:
    for where, tmpl in (("claim", '{"claim": "a \\u%04x b", "doc_id": "1", "sentences": ["x."]}'),
                        ("nested key", '{"claim": "a.", "doc_id": "1", "sentences": ["x."], "m": {"k\\u%04x": 1}}'),
                        ("deep list", '{"claim": "a.", "doc_id": "1", "sentences": ["x.", [[["\\u%04x"]]]]}')):
        body = ('{"claim": "ok.", "doc_id": "0", "sentences": ["y."]}\n' + tmpl % cp + "\n").encode()
        r = three_ways(body, 2)
        want = f"line 2: not valid Unicode text (lone surrogate \\u{cp:04x}"
        ok = all(usage(rc, e, want) for rc, e in r)
        rec(f"R11 U+{cp:04X} in {where}: stdin/claims/corpus exit 2 naming line+cp", ok, " ; ".join(f"rc={rc} {e.strip().splitlines()[-1][:110] if e.strip() else ''}" for rc, e in r))
# reversed pair (low then high) is two lone surrogates
r = three_ways(b'{"claim": "\\udc00\\ud800", "doc_id": "1", "sentences": ["x."]}\n', 1)
rec("R11 reversed pair \\udc00\\ud800 rejected", all(usage(rc, e, "line 1", "lone surrogate \\udc00") for rc, e in r), [x[0] for x in r])
# paired surrogates round-trip through stdin and file
pairs = ["\\ud83d\\ude00", "\\ud800\\udc00", "\\udbff\\udfff", "\\ud834\\udd1e"]
for pe in pairs:
    exp = json.loads('"%s"' % pe)
    line = ('{"claim": "p %s q."}\n' % pe).encode()
    rc, out, err = shadow(line, "-")
    got = [json.loads(x)["claim"] for x in out.split("\n") if x]
    f = os.path.join(T, "pair.jsonl"); open(f, "wb").write(line); rc2, out2, _ = shadow(b"", f)
    got2 = [json.loads(x)["claim"] for x in out2.split("\n") if x]
    rec(f"R11 paired {pe} round-trips (stdin+file)", rc == rc2 == 0 and got == got2 == [f"p {exp} q."] and out.encode("utf-8"), f"rc={rc},{rc2} {got!r}")
# raw UTF-8 encoded surrogate bytes (CESU/WTF-8 style) are not UTF-8: exit 2 'not UTF-8'
rc, _, err = shadow(b'{"claim": "\xed\xa0\x80"}\n', "-")
rec("R11 raw ED A0 80 bytes on stdin -> not UTF-8 exit 2", usage(rc, err, "not UTF-8"), f"rc={rc}")
# fuzz: random strings mixing BMP, astral, lone surrogate escapes
rnd2 = random.Random(7); fbad = []
for i in range(400):
    parts, lone = [], None
    for _ in range(rnd2.randrange(1, 8)):
        t = rnd2.randrange(5)
        if t == 0: parts.append(chr(rnd2.randrange(0x20, 0x7f)).replace('"', "q").replace("\\", "b"))
        elif t == 1: parts.append(chr(rnd2.randrange(0x1F300, 0x1F6FF)))
        elif t == 2:
            hi, lo = rnd2.randrange(0xD800, 0xDC00), rnd2.randrange(0xDC00, 0xE000); parts.append("\\u%04x\\u%04x" % (hi, lo))
        elif t == 3:
            cp = rnd2.randrange(0xD800, 0xE000); parts.append("\\u%04x" % cp + "z")
            lone = lone or cp
        else: parts.append("\u2028\u00e9")
    s = "".join(parts)
    line = ('{"claim": "%s"}\n' % s).encode("utf-8")
    rc, out, err = shadow(line, "-")
    if lone is not None:
        if not usage(rc, err, "line 1: not valid Unicode text (lone surrogate \\u%04x" % lone): fbad.append((s[:40], rc, err[-120:]))
    else:
        if rc != 0 or [json.loads(x)["claim"] for x in out.split("\n") if x] != [json.loads('"%s"' % s)]: fbad.append((s[:40], rc, err[-120:]))
rec("R11 fuzz 400 claims (pairs/lone/astral/separators): lone -> exit 2 naming first cp; else exact echo", not fbad, fbad[:3])

# ---------------- 5. CR-only, live ----------------
cr = b'{"claim": "a."}\r{"claim": "b."}\r'
rc, out, err = shadow(cr, "-")
f = os.path.join(T, "cr.jsonl"); open(f, "wb").write(cr); rc2, out2, err2 = shadow(b"", f)
n2 = len([x for x in out2.split("\n") if x])
rec("CR-only known issue as CHANGELOG states (stdin exit 2, file exit 0 with 2 claims)", rc == 2 and "Traceback" not in err and rc2 == 0 and n2 == 2,
    f"stdin rc={rc} {err.strip().splitlines()[-1][:120] if err.strip() else ''} | file rc={rc2} claims={n2}")
json.dump(res, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "adversarial-results.json"), "w", encoding="utf-8"), indent=1)
print(f"\n{sum(r[1]=='BUG' for r in res)} BUG / {len(res)}")
