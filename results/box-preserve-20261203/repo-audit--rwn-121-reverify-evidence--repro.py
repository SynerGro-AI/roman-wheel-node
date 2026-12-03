"""Independent adversarial repros for RWN 1.2.1 B1/B2/B3/F1-F4. Usage: repro.py <src-dir> <workdir>. No doubles."""
import io, json, locale, os, subprocess, sys, contextlib, shutil
SRC, W = sys.argv[1], sys.argv[2]
sys.path.insert(0, SRC)
os.makedirs(W, exist_ok=True)
R = {}
def rec(k, ok, detail=""):
    R[k] = ("OK " if ok else "BUG ") + str(detail)[:220]
enc = locale.getpreferredencoding(False)
R["_env"] = f"py={sys.version.split()[0]} plat={sys.platform} locale={enc} utf8mode={sys.flags.utf8_mode} stdout={sys.stdout.encoding}"
from roman_wheel_node.trace import ClaimTrace, replay
from roman_wheel_node.sources import OverlapScorer, LocalSources
from roman_wheel_node import shadow as SH, fit as FIT
CL = "IL-6 \u2265 2 pg/mL in \u03b1-cells, caf\u00e9 \u2014 \U0001F9EA \u4e2d\u6587"
# B1a trace write + replay
d = os.path.join(W, "b1"); shutil.rmtree(d, ignore_errors=True); os.makedirs(d)
try:
    t = ClaimTrace(os.path.join(d, "audit.jsonl")); t.submit(CL, {"overlap": OverlapScorer().score(CL, [CL])}, a=1)
    raw = open(os.path.join(d, "audit.jsonl"), "rb").read()
    raw.decode("utf-8"); rep = replay(os.path.join(d, "audit.jsonl"))
    rec("B1 trace write+replay non-ASCII (incl. astral emoji, CJK)", CL in raw.decode("utf-8") and rep.n_records == 1, f"n={rep.n_records}")
except Exception as e:
    rec("B1 trace write+replay non-ASCII (incl. astral emoji, CJK)", False, repr(e))
# B1b ShadowRunner.observe must not degrade to error:UnicodeEncodeError
try:
    r = SH.ShadowRunner(os.path.join(d, "sh"), sources=lambda c, s: {"overlap": OverlapScorer().score(c, s), "nli2": {"S": 0.9, "C": 0.0}}, trusted_units=[CL])
    v = r.observe(CL, [CL]); rec("B1 ShadowRunner.observe non-ASCII", "Unicode" not in v.reason, f"{v.outcome} {v.reason}")
except Exception as e:
    rec("B1 ShadowRunner.observe non-ASCII", False, repr(e))
# B1c CLI from file, from stdin, with U+2028 (legal raw inside a JSON string with ensure_ascii=False)
CL2 = "line\u2028sep and NEL\u0085 caf\u00e9"
for label, claim in (("plain", CL), ("U+2028/U+0085", CL2)):
    cf = os.path.join(d, f"claims-{len(claim)}.jsonl"); co = os.path.join(d, "corpus.jsonl")
    open(cf, "wb").write((json.dumps({"claim": claim, "evidence": [claim]}, ensure_ascii=False) + "\n").encode("utf-8"))
    open(co, "wb").write((json.dumps({"doc_id": "d1", "sentences": [claim]}, ensure_ascii=False) + "\n").encode("utf-8"))
    for how in ("file", "stdin"):
        env = dict(os.environ, PYTHONPATH=SRC)
        arg = cf if how == "file" else "-"
        p = subprocess.run([sys.executable, "-m", "roman_wheel_node.shadow", arg, "--log-dir", os.path.join(d, f"cli-{how}-{len(claim)}"), "--corpus", co],
                           input=open(cf, "rb").read() if how == "stdin" else None, capture_output=True, env=env, timeout=300)
        err = p.stderr.decode("utf-8", "replace")
        ok = p.returncode in (0, 1) and "Traceback" not in err
        try:
            out_claims = [json.loads(l)["claim"] for l in p.stdout.decode("utf-8").split("\n") if l.startswith("{\"claim")]
        except Exception as e:
            out_claims = [repr(e)]
        rec(f"B1 shadow CLI {how} {label}", ok and (not out_claims or out_claims[0] == claim),
            f"rc={p.returncode} out={out_claims[:1]!r} err_tail={err.strip().splitlines()[-1] if err.strip() else ''}")
# B1d fit.load_examples UTF-8 independent of locale
ef = os.path.join(d, "ex.jsonl"); open(ef, "wb").write((json.dumps({"claim": CL, "evidence": [CL], "label": "SUPPORT"}, ensure_ascii=False) + "\n").encode("utf-8"))
try:
    rec("B1 fit.load_examples non-ASCII", FIT.load_examples(ef)[0]["claim"] == CL)
except Exception as e:
    rec("B1 fit.load_examples non-ASCII", False, repr(e))
# B2 errors.jsonl unwritable -> stderr; and stderr itself broken must not raise
d2 = os.path.join(W, "b2"); shutil.rmtree(d2, ignore_errors=True)
r = SH.ShadowRunner(d2, sources=LocalSources(), trusted_units=["x."]); os.makedirs(os.path.join(d2, "errors.jsonl"))
buf = io.StringIO()
with contextlib.redirect_stderr(buf):
    r._error("probe", ValueError("caf\u00e9 boom"))
rec("B2 unwritable errors.jsonl -> stderr", "could not write" in buf.getvalue() and "caf" in buf.getvalue(), buf.getvalue().strip()[:150])
class Closed(io.StringIO):
    def write(self, s): raise ValueError("I/O operation on closed file")
try:
    with contextlib.redirect_stderr(Closed()):
        r._error("probe2", ValueError("x"))
    rec("B2 stderr broken too: does not raise into agent", True, f"errors={r.errors}")
except Exception as e:
    rec("B2 stderr broken too: does not raise into agent", False, repr(e))
asc = io.TextIOWrapper(io.BytesIO(), encoding="ascii", errors="strict")
with contextlib.redirect_stderr(asc):
    r._error("probe3", ValueError("\u2265 non-ascii"))
asc.flush(); got = asc.buffer.getvalue().decode("ascii")
rec("B2 ascii-only stderr still gets the message (backslashreplace)", "could not write" in got and "\\u2265" in got, got.strip()[:120])
# B3 missing / bad model sources are named
d3 = os.path.join(W, "b3"); shutil.rmtree(d3, ignore_errors=True)
for label, kw in (("nli2 nonexistent local path", {"nli2": os.path.join(W, "no-such-model")}),
                  ("nli_dir nonexistent", {"nli_dir": os.path.join(W, "no-such-onnx")}),
                  ("nothing configured", {"sources": LocalSources()})):
    buf = io.StringIO()
    with contextlib.redirect_stderr(buf):
        try:
            r = SH.ShadowRunner(os.path.join(d3, label.replace(" ", "_")), trusted_units=["IL-6 rises."], **kw)
            v = r.observe("IL-6 rises.", ["IL-6 rises."])
            errs = getattr(r.sources, "errors", {})
        except Exception as e:
            v, errs = None, repr(e)
    s = buf.getvalue()
    ok = v is not None and v.reason.startswith("error:missing_source:") and "KeyError" not in v.reason and "needs source(s)" in s
    rec(f"B3 {label}", ok, f"reason={getattr(v,'reason',None)} errs={errs} stderr={s.strip()[:160]!r}")
# F1-F4 CLI
def rows(n=60, pos=None):
    pos = set(range(0, n, 2)) if pos is None else set(pos); out = []
    for i in range(n):
        u = (i * 0.7548776662466927) % 1.0; sup = i in pos
        out.append({"id": f"r{i}", "claim": f"c{i}", "evidence": ["e."], "label": "SUPPORT" if sup else "NEI", "scores": {"overlap": {"S": (0.4 + 0.6 * u) if sup else 0.55 * u}}})
    return out
def wr(p, items):
    with open(p, "wb") as f:
        for x in items: f.write(((x if isinstance(x, str) else json.dumps(x)) + "\n").encode("utf-8") if not isinstance(x, bytes) else x)
    return p
def cli(*a):
    p = subprocess.run([sys.executable, "-m", "roman_wheel_node.fit", *a], capture_output=True, env=dict(os.environ, PYTHONPATH=SRC), timeout=300)
    return p.returncode, p.stderr.decode("utf-8", "replace")
f4 = os.path.join(W, "f"); os.makedirs(f4, exist_ok=True); out = os.path.join(f4, "p.json")
good = wr(os.path.join(f4, "good.jsonl"), rows())
for fo in ("1", "0", "-1", "3", "abc", "99999999999"):
    rc, e = cli(good, "-o", out, "--profile", "lex=overlap", "--folds", fo)
    want_ok = fo == "3"
    rec(f"F1/F2 --folds {fo}", ("Traceback" not in e) and ((rc == 0) if want_ok else rc in (1, 2)), f"rc={rc} {e.strip().splitlines()[-1][:150] if e.strip() else ''}")
for fo in (1, 0, -1, 2.0, True, None, "3"):
    try:
        FIT.fit_profile(rows(), ["overlap"], folds=fo); rec(f"F2 API fit_profile folds={fo!r}", False, "accepted")
    except FIT.FitError as e:
        rec(f"F2 API fit_profile folds={fo!r}", True, f"FitError: {e}")
    except Exception as e:
        rec(f"F2 API fit_profile folds={fo!r}", False, repr(e))
# F3: all positives in one fold (indices 0,5,10,...) with totals that pass the old check
for label, pos in (("all 12 positives in fold 1", range(0, 60, 5)), ("fold 3 has no positive", [i for i in range(60) if i % 5 != 2 and i % 2 == 0]),
                   ("fold 2 all positive", [i for i in range(60) if i % 5 == 1 or i % 7 == 0])):
    try:
        FIT.fit_profile(rows(60, pos), ["overlap"], folds=5); rec(f"F3 API {label}", False, "accepted")
    except FIT.FitError as e:
        rec(f"F3 API {label}", "fold" in str(e), str(e)[:150])
    except Exception as e:
        rec(f"F3 API {label}", False, repr(e))
    rc, e = cli(wr(os.path.join(f4, "f3.jsonl"), rows(60, pos)), "-o", out, "--profile", "lex=overlap")
    rec(f"F3 CLI {label}", rc in (1, 2) and "Traceback" not in e, f"rc={rc} {e.strip().splitlines()[-1][:150] if e.strip() else ''}")
# F4 bad inputs
cases = {
  "not JSON line": [rows()[0], "not json"],
  "bad label": [dict(rows()[0], label="MAYBE")],
  "JSON array not object": ["[1,2]"],
  "label is bool": [dict(rows()[0], label=True)],
  "missing claim": [{"label": "SUPPORT", "evidence": []}],
  "UTF-8 BOM": [b"\xef\xbb\xbf" + json.dumps(rows()[0]).encode() + b"\n"],
  "cp1252 bytes": [b'{"claim": "caf\xe9", "evidence": [], "label": "SUPPORT"}\n'],
  "NaN score": [dict(rows()[0], scores={"overlap": {"S": float("nan")}})],
  "deeply nested": ["[" * 100000 + "]" * 100000],
}
for k, items in cases.items():
    rc, e = cli(wr(os.path.join(f4, "bad.jsonl"), items), "-o", out, "--profile", "lex=overlap")
    rec(f"F4 {k}", rc in (1, 2) and "Traceback" not in e, f"rc={rc} tb={'Traceback' in e} {e.strip().splitlines()[-1][:150] if e.strip() else ''}")
for k, path in (("missing file", os.path.join(f4, "nope.jsonl")), ("directory", f4)):
    rc, e = cli(path, "-o", out, "--profile", "lex=overlap")
    rec(f"F4 {k}", rc in (1, 2) and "Traceback" not in e, f"rc={rc} tb={'Traceback' in e} {e.strip().splitlines()[-1][:150] if e.strip() else ''}")
for k, o in (("out in missing dir", os.path.join(f4, "no", "dir", "p.json")), ("out is a directory", f4)):
    rc, e = cli(good, "-o", o, "--profile", "lex=overlap")
    rec(f"F4 {k}", (rc in (1, 2) or (rc == 0 and os.path.isfile(o))) and "Traceback" not in e, f"rc={rc} exists={os.path.isfile(o)} {e.strip().splitlines()[-1][:150] if e.strip() else ''}")
print(json.dumps(R, indent=1, ensure_ascii=True))
