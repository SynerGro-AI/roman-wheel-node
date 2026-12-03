"""One-off: replace quoted SciFact text in tracked phase3 outputs with SciFact IDs (claim id, doc id, sentence index)."""
import json, os, re, sys
REPO = sys.argv[1]; DATA = "/tmp/scifact/data"
sys.path.insert(0, os.path.join(REPO, "phase3"))
from factcheck.scifact import load_claims, load_corpus
corpus = load_corpus(DATA)
claims = {f"{sp}:{c.claim_id}": c for sp in ("train", "dev") for c in load_claims(DATA, sp)}
removed = {"claim": 0, "title": 0, "quote": 0, "rationale": 0}
def ws(s): return " ".join(s.split())
def quote_sentences(docs, q):
    """(doc, idx) of the abstract sentences a verbatim judge quote comes from."""
    q = ws(q); hits = []
    for d in docs:
        for i, s in enumerate(corpus[d].sentences):
            s2 = ws(s)
            if s2 and (q in s2 or s2 in q): hits.append([d, i])
    if hits: return hits, "exact"
    qt = set(re.findall(r"\w+", q.lower())); best = (0.0, None)
    for d in docs:
        for i, s in enumerate(corpus[d].sentences):
            st = set(re.findall(r"\w+", s.lower()))
            r = len(qt & st) / max(1, len(qt))
            if r > best[0]: best = (r, [d, i])
    return ([best[1]], "near") if best[0] >= 0.8 else ([], "none")
# --- label_review.json
p = os.path.join(REPO, "results/phase3/label_review.json"); lr = json.load(open(p))
new = {}
for split, xs in lr.items():
    new[split] = []
    for x in xs:
        c = claims[x["key"]]
        assert ws(c.claim) == ws(x["claim"]), x["key"]
        removed["claim"] += 1
        docs = list(c.cited_doc_ids)
        rat = [list(r) for r in c.rationale if r[0] in corpus and r[1] < len(corpus[r[0]].sentences)][:2]
        assert [ws(corpus[d].sentences[i]) for d, i in rat] == [ws(r) for r in x["rationale"]], x["key"]
        removed["rationale"] += len(x["rationale"])
        if x["title"]:
            assert corpus[x["doc"]].title == x["title"]; removed["title"] += 1
        qs, qm = [], "no quote"
        if x["quote"]:
            qs, qm = quote_sentences(docs, x["quote"]); removed["quote"] += 1
            assert qs, (x["key"], x["quote"])
            if qm != "exact": print("near match", x["key"], qs)
        new[split].append({"key": x["key"], "claim_id": int(c.claim_id), "gold": x["gold"], "panel": x["panel"],
                           "min_conf": x["min_conf"], "doc": x["doc"], "quote_sentences": qs, "quote_match": qm, "rationale": rat})
        assert {k: x[k] for k in ("key", "gold", "panel", "min_conf", "doc")} == {k: new[split][-1][k] for k in ("key", "gold", "panel", "min_conf", "doc")}
json.dump(new, open(p, "w"), indent=1); open(p, "a").write("")
# --- scifact.json label_noise_candidates
p = os.path.join(REPO, "results/phase3/scifact.json"); raw = open(p).read(); sf = json.loads(raw)
before = json.loads(raw)
for cond, C in sf["conditions"].items():
    for x in C.get("label_noise_candidates", []):
        assert ws(claims[x["key"]].claim) == ws(x.pop("claim")); removed["claim"] += 1
        x["claim_id"] = int(claims[x["key"]].claim_id)
json.dump(sf, open(p, "w"), indent=1, sort_keys=True)
# verify: identical except removed claim text / added claim_id
for cond, C in before["conditions"].items():
    for x in C.get("label_noise_candidates", []): x.pop("claim"); x["claim_id"] = int(claims[x["key"]].claim_id)
assert json.load(open(p)) == before
# --- scifact.txt / scifact_p3b.txt candidate lines
pat = re.compile(r"^(  (?:dev|train):\d+\s+gold=\S+\s+panel=\S+)\s+(.+)$")
for f in ("results/phase3/scifact.txt", "results/phase3/scifact_p3b.txt"):
    p = os.path.join(REPO, f); out = []
    for line in open(p).read().split("\n"):
        m = pat.match(line)
        if m:
            key = m.group(1).split()[0]
            assert claims[key].claim[:110].strip() == m.group(2).strip(), (f, key)
            line = m.group(1).rstrip() + f"  (SciFact {key.split(':')[0]} claim id {claims[key].claim_id}; cited docs {','.join(claims[key].cited_doc_ids)})"
            removed["claim"] += 1
        out.append(line)
    open(p, "w").write("\n".join(out))
print(removed, sum(removed.values()))
