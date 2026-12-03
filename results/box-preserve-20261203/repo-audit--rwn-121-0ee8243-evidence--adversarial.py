"""Adversarial repros for roman-wheel-node 1.2.1 fixes R1-R4 (run with the clone's venv python, cwd = clone)."""
import json, os, subprocess, sys, tempfile
PY = sys.executable
T = tempfile.mkdtemp(prefix="rv-adv-", dir="/workspace/rv-rwn121")
res = []
def shadow(stdin, *args, stdin_mode=None):
    cmd = [PY, "-m", "roman_wheel_node.shadow", "--log-dir", os.path.join(T, "d"), *args]
    if stdin_mode == "closed":
        p = subprocess.run(" ".join(cmd) + " 0<&-", shell=True, capture_output=True, timeout=120)
    elif stdin_mode == "devnull":
        p = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, timeout=120)
    else:
        p = subprocess.run(cmd, input=stdin, capture_output=True, timeout=120)
    return p.returncode, p.stdout.decode("utf-8", "replace"), p.stderr.decode("utf-8", "replace")
def rec(name, ok, detail):
    res.append((name, "OK" if ok else "BUG", detail)); print(("OK " if ok else "BUG"), name, "|", detail[:300].replace("\n", " / "))
def clean(rc, err, want_rc=(0, 2)):
    return rc in want_rc and "Traceback" not in err

# ---- R1 splitlines ----
sep_claims = ["a\u2028b", "a\u2029b", "a\x85b", "a\x0bb", "a\x0cb", "a\x1cb", "a\x1db", "a\x1eb", "caf\u00e9 \U0001F600"]
for nl, label in (("\n", "LF"), ("\r\n", "CRLF")):
    lines = [json.dumps({"claim": c}, ensure_ascii=False) for c in sep_claims]
    rc, out, err = shadow((nl.join(lines) + nl).encode(), "-")
    got = [json.loads(x)["claim"] for x in out.split("\n") if x.strip()]
    rec(f"R1 stdin {label} 9 separator claims", rc == 0 and got == sep_claims, f"rc={rc} n={len(got)} {err[-200:]}")
    f = os.path.join(T, f"c-{label}.jsonl"); open(f, "wb").write((nl.join(lines) + nl).encode())
    rc, out, err = shadow(b"", f)
    got = [json.loads(x)["claim"] for x in out.split("\n") if x.strip()]
    rec(f"R1 file {label} 9 separator claims", rc == 0 and got == sep_claims, f"rc={rc} n={len(got)} {err[-200:]}")
rc, out, err = shadow(b'{"claim": "a"}\r{"claim": "b"}\r', "-")
rec("R1 stdin CR-only line endings: clean (error or 2 claims)", clean(rc, err), f"rc={rc} out_lines={len([x for x in out.split(chr(10)) if x])} {err[-200:]}")
f = os.path.join(T, "cr.jsonl"); open(f, "wb").write(b'{"claim": "a"}\r{"claim": "b"}\r')
rc2, out2, err2 = shadow(b"", f)
rec("R1 CR-only: stdin and file agree", (rc, len(out.split("\n"))) == (rc2, len(out2.split("\n"))), f"stdin rc={rc} file rc={rc2} file_out_lines={len([x for x in out2.split(chr(10)) if x])}")
rc, out, err = shadow("\ufeff".encode() + b'{"claim": "a"}\n', "-")
rec("R1 stdin UTF-8 BOM: clean", clean(rc, err), f"rc={rc} {err[-200:]}")
rc, out, err = shadow(b'{"claim": "a"}', "-")
rec("R1 stdin no trailing newline", rc == 0 and len([x for x in out.split("\n") if x]) == 1, f"rc={rc}")
rc, out, err = shadow(b"\n\r\n  \t\n", "-")
rec("R1 stdin blank/whitespace only", clean(rc, err), f"rc={rc} {err[-150:]}")

# ---- R2 stdin ----
rc, out, err = shadow(None, "-", stdin_mode="closed")
rec("R2 closed stdin (fd 0 closed)", clean(rc, err), f"rc={rc} {err[-300:]}")
rc, out, err = shadow(None, "-", stdin_mode="devnull")
rec("R2 empty stdin (/dev/null)", clean(rc, err), f"rc={rc} {err[-200:]}")
rc, out, err = shadow(os.urandom(4096) + b"\n", "-")
rec("R2 binary stdin (random bytes)", clean(rc, err, (2,)) and "not UTF-8" in err, f"rc={rc} {err[-200:]}")
rc, out, err = shadow(b"\x00\x00\x00\n", "-")
rec("R2 NUL bytes stdin", clean(rc, err, (2,)), f"rc={rc} {err[-200:]}")
rc, out, err = shadow('{"claim": "a"}\n'.encode("utf-16"), "-")
rec("R2 UTF-16 stdin", clean(rc, err, (2,)), f"rc={rc} {err[-200:]}")
rc, out, err = shadow(b'{"claim": "\\ud800"}\n', "-")
rec("R2 lone surrogate escape in JSON", clean(rc, err), f"rc={rc} {err[-200:]}")
for bad, what in ((b'"just a string"\n', "string"), (b"null\n", "null"), (b"123\n", "number"), (b"NaN\n", "NaN"),
                  (b'{"claim": 5}\n', "claim=int"), (b'{"evidence": ["x"]}\n', "no claim key"),
                  (b'{"claim": "a", "evidence": 5}\n', "evidence=int"), (b'{"claim": "a", "evidence": [1, {}]}\n', "evidence=non-str items"),
                  (b'{"claim": "a", "doc_ids": 5}\n', "doc_ids=int"), (b'{"claim": "a", "doc_ids": [{}]}\n', "doc_ids=[{}]"),
                  (b'{"claim": "a", "a": "x"}\n', "a=str")):
    rc, out, err = shadow(bad, "-")
    rec(f"R2 stdin {what}", clean(rc, err), f"rc={rc} {err[-200:]}")
    rc, out, err = shadow(bad, "--trust-given-evidence", "-")
    rec(f"R2 stdin {what} --trust-given-evidence", clean(rc, err), f"rc={rc} {err[-200:]}")
corp = os.path.join(T, "corp.jsonl"); open(corp, "w", encoding="utf-8").write('{"doc_id": "1", "sentences": ["s one.", 5, null]}\n')
rc, out, err = shadow(b'{"claim": "a", "doc_ids": ["1"]}\n', "--corpus", corp, "-")
rec("R2 corpus with non-str sentences", clean(rc, err), f"rc={rc} {err[-200:]}")
rc, out, err = shadow(b"", os.path.join(T))
rec("R2 claims path is a directory", clean(rc, err, (2,)), f"rc={rc} {err[-200:]}")
deep_pol = os.path.join(T, "deep_pol.json"); open(deep_pol, "w").write("[" * 200000)
rc, out, err = shadow(b'{"claim": "a"}\n', "--policy-file", deep_pol, "-")
rec("R2/R3 deep --policy-file", clean(rc, err), f"rc={rc} {err[-200:]}")
rc, out, err = shadow(b'{"claim": "a"}\n', "--policy-file", os.path.join(T, "nope.json"), "-")
rec("R2 missing --policy-file", clean(rc, err), f"rc={rc} {err[-200:]}")
garb = os.path.join(T, "garb.json"); open(garb, "wb").write(b"\xff\xfe{")
rc, out, err = shadow(b'{"claim": "a"}\n', "--policy-file", garb, "-")
rec("R2 binary --policy-file", clean(rc, err), f"rc={rc} {err[-200:]}")

# ---- R3 deep nesting (fit) ----
from roman_wheel_node import fit as FIT
import roman_wheel_node.shadow as SH
def fitcli(path, *extra):
    p = subprocess.run([PY, "-m", "roman_wheel_node.fit", path, "-o", os.path.join(T, "p.json"), *extra], capture_output=True, timeout=300)
    return p.returncode, p.stderr.decode("utf-8", "replace")
# find the deepest list json.loads accepts, then put a just-parseable nested value inside a claim
lo, hi = 1, 200000
while lo < hi:
    m = (lo + hi + 1) // 2
    try: json.loads("[" * m + "]" * m); lo = m
    except RecursionError: hi = m - 1
print("max json.loads depth:", lo)
for depth, label in ((200000, "lists 200k"), (lo + 1, "lists max+1"), (100000, "dicts 100k")):
    s = ('{"a":' * depth) if "dict" in label else "[" * depth
    f = os.path.join(T, "deep.jsonl"); open(f, "w", encoding="utf-8").write(s + "\n")
    rc, err = fitcli(f); rec(f"R3 fit CLI deep {label}", rc == 2 and "Traceback" not in err, f"rc={rc} {err[-200:]}")
    try: FIT.load_examples(f); rec(f"R3 load_examples {label}", False, "no error")
    except FIT.FitError as e: rec(f"R3 load_examples {label}", True, str(e)[:120])
    except BaseException as e: rec(f"R3 load_examples {label}", False, repr(e)[:200])
# parseable-but-deep values inside fields: claim/evidence/label/scores
for field in ("claim", "evidence", "label", "scores", "id", "extra"):
    val = "[" * (lo - 300) + "]" * (lo - 300)
    line = '{"claim": "c", "label": true, "%s": %s}' % (field, val) if field != "claim" else '{"claim": %s, "label": true}' % val
    f = os.path.join(T, "deepf.jsonl"); open(f, "w", encoding="utf-8").write(line + "\n")
    rc, err = fitcli(f); rec(f"R3 fit CLI max-depth value in '{field}'", rc in (1, 2) and "Traceback" not in err, f"rc={rc} {err[-200:]}")
# shadow echoes items with json.dumps: a just-parseable deep extra field
val = "[" * (lo - 300) + "]" * (lo - 300)
rc, out, err = shadow(('{"claim": "c", "meta": %s}\n' % val).encode(), "-")
rec("R3 shadow echo of max-depth extra field", clean(rc, err), f"rc={rc} {err[-300:]}")
rc, out, err = shadow(('{"claim": "c", "evidence": %s}\n' % val).encode(), "--trust-given-evidence", "-")
rec("R3 shadow max-depth evidence --trust-given-evidence", clean(rc, err), f"rc={rc} {err[-300:]}")

# ---- R4 wording / malformed label ----
rows = [{"claim": f"c{i}", "label": i % 2 == 0, "scores": {"overlap": {"S": 0.5}}} for i in range(12)]
try: FIT.fit_policy(rows, profiles={"lex": ("overlap",)}, folds=3)
except FIT.FitError as e: rec("R4a wording folds=3", str(e) == "need at least 30 examples for 3-fold cross-fitting; got 12", str(e))
from roman_wheel_node.policy import load_policy
try:
    node = SH.FrozenNode(os.path.join(T, "trace.jsonl"), load_policy(), profile="local-lite")
except TypeError:
    import inspect; print(inspect.signature(SH.FrozenNode.__init__)); raise
srcs = list(node.prof.sources); print("local-lite sources", srcs)
cases = {"float": 0.5, "list": [0.5], "str": "x", "S=str-num": {"S": "0.5"}, "S=NaN": {"S": float("nan")}, "S=2": {"S": 2},
         "S=-0.1": {"S": -0.1}, "S=None": {"S": None}, "S=True": {"S": True}, "S=huge-int": {"S": 10 ** 400}, "S=inf": {"S": float("inf")},
         "S=dict": {"S": {}}, "noS": {"C": 0.5}, "None": None, "empty dict": {}}
for k, v in cases.items():
    raw = {s: {"S": 0.5, "C": 0.5} for s in srcs}; raw[srcs[0]] = v
    try:
        vd = node.decide("claim", raw, 1)
        want = "error:missing_source" if v is None else "error:malformed_score"
        ok = vd.outcome != "ACCEPT" and (vd.reason.startswith(want) or not vd.reason.startswith("error:"))
        rec(f"R4b {srcs[0]}={k}", ok, f"{vd.outcome} {vd.reason}")
    except BaseException as e:
        rec(f"R4b {srcs[0]}={k}", False, f"uncaught {type(e).__name__}: {str(e)[:150]}")
# absent source entirely
raw = {s: {"S": 0.5} for s in srcs[1:]}
vd = node.decide("claim", raw, 1); rec("R4b absent source", vd.reason.startswith("error:missing_source"), vd.reason)
vd = node.decide("claim", "notamapping", 1); rec("R4b raw not a mapping", vd.outcome != "ACCEPT", vd.reason)
json.dump(res, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "adversarial-results.json"), "w"), indent=1)
print(f"\n{sum(r[1]=='BUG' for r in res)} BUG / {len(res)}")
