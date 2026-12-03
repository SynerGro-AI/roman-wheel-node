"""Scan tracked files on git refs for verbatim text from SciFact / HealthVer / COVID-Fact / Climate-FEVER."""
import csv, json, re, subprocess, sys, collections
csv.field_size_limit(10**9)
N = 7
def norm(s): return re.sub(r"[^0-9a-z]+", " ", s.lower()).split()
items = []  # (dataset, kind, id, text)
SF = "/tmp/scifact/data"
for sp in ("train", "dev", "test"):
    for l in open(f"{SF}/claims_{sp}.jsonl"):
        c = json.loads(l); items.append(("scifact", "claim", f"{sp}:{c['id']}", c["claim"]))
for l in open(f"{SF}/corpus.jsonl"):
    d = json.loads(l)
    items.append(("scifact", "title", str(d["doc_id"]), d["title"]))
    for i, s in enumerate(d["abstract"]): items.append(("scifact", "sent", f"{d['doc_id']}:{i}", s))
P = "/workspace/p3c_datasets"
for f in ("hv_train.csv", "hv_dev.csv", "hv_test.csv"):
    for r in csv.DictReader(open(f"{P}/{f}")):
        items.append(("healthver", "claim", r["id"], r["claim"])); items.append(("healthver", "evidence", r["id"], r["evidence"]))
for i, l in enumerate(open(f"{P}/covidfact.jsonl")):
    c = json.loads(l); items.append(("covidfact", "claim", str(i), c["claim"]))
    for j, e in enumerate(c.get("evidence", [])): items.append(("covidfact", "evidence", f"{i}:{j}", e))
for l in open(f"{P}/cfever.jsonl"):
    c = json.loads(l); items.append(("climatefever", "claim", c["claim_id"], c["claim"]))
    for e in c["evidences"]: items.append(("climatefever", "evidence", e["evidence_id"], e["evidence"]))
idx = collections.defaultdict(set)
for k, (ds, kind, iid, t) in enumerate(items):
    w = norm(t)
    if len(w) < 5: continue
    n = min(N, len(w))
    for i in range(len(w) - n + 1): idx[tuple(w[i:i + n])].add(k)
def text_of(ref, path):
    raw = subprocess.run(["git", "show", f"{ref}:{path}"], capture_output=True).stdout
    if b"\0" in raw[:8000]: return None
    s = raw.decode("utf-8", "replace")
    if path.endswith(".json"):
        try:
            o = json.loads(s); out = []
            def walk(x):
                if isinstance(x, str): out.append(x)
                elif isinstance(x, dict):
                    for a, b in x.items(): out.append(a); walk(b)
                elif isinstance(x, list):
                    for b in x: walk(b)
            walk(o); s = "\n".join(out)
        except Exception: pass
    return s
def scan(ref, verbose=False):
    files = subprocess.run(["git", "ls-tree", "-r", "--name-only", ref], capture_output=True, text=True).stdout.split()
    res = {}
    for p in files:
        s = text_of(ref, p)
        if s is None: continue
        w = norm(s); hits = collections.Counter()
        seen = set()
        for n in range(5, N + 1):
            for i in range(len(w) - n + 1):
                for k in idx.get(tuple(w[i:i + n]), ()):
                    if min(N, len(norm(items[k][3]))) == n: seen.add(k)
        if seen: res[p] = sorted(seen)
    return res
if __name__ == "__main__":
    for ref in sys.argv[1:]:
        r = scan(ref)
        print(f"=== {ref}: {sum(len(v) for v in r.values())} matched items in {len(r)} files")
        for p, ks in r.items():
            c = collections.Counter((items[k][0], items[k][1]) for k in ks)
            print(f"  {p}: {dict(c)}")
            for k in ks[:4]: print("     ", items[k][0], items[k][1], items[k][2], "|", items[k][3][:90])
