#!/usr/bin/env python3
"""Read-only audit of Commons curated beach categories: licence, people signals."""
import json, re, sys, urllib.request, urllib.parse, time
UA = "SeraphinaStudioAudit/0.1 (spec review; github.com/SynerGro-AI)"
API = "https://commons.wikimedia.org/w/api.php"
def get(params):
    params = {**params, "format": "json", "formatversion": "2"}
    req = urllib.request.Request(API + "?" + urllib.parse.urlencode(params), headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)
def members(cat):
    out, cont = [], {}
    while True:
        d = get({"action": "query", "list": "categorymembers", "cmtitle": cat, "cmtype": "file", "cmlimit": "500", **cont})
        out += [m["title"] for m in d["query"]["categorymembers"]]
        if "continue" not in d: return out
        cont = d["continue"]
OK_LIC = re.compile(r"^(cc0|public domain|pd\b|cc by (2\.0|2\.5|3\.0|4\.0))", re.I)
PEOPLE = re.compile(r"(nud|naked|topless|swimwear|bikini|swimsuit|people|men\b|women|girls|boys|children|portrait|bathers|sunbath|swimmers|surfers|persons|humans)", re.I)
cats = sys.argv[1:]
titles = sorted({t for c in cats for t in members(c)})
rows = []
for i in range(0, len(titles), 50):
    batch = titles[i:i+50]
    d = get({"action": "query", "titles": "|".join(batch), "prop": "imageinfo|categories|pageprops",
             "iiprop": "extmetadata|sha1|size", "iiextmetadatafilter": "LicenseShortName|Artist",
             "cllimit": "max", "clshow": "!hidden"})
    ids = {}
    for p in d["query"]["pages"]:
        ii = (p.get("imageinfo") or [{}])[0]
        lic = ii.get("extmetadata", {}).get("LicenseShortName", {}).get("value", "")
        pcats = [c["title"][9:] for c in p.get("categories", [])]
        rows.append({"title": p["title"], "pageid": p["pageid"], "licence": lic,
                     "licence_ok": bool(OK_LIC.match(lic.strip())) and "SA" not in lic.upper().split(),
                     "people_cats": [c for c in pcats if PEOPLE.search(c)], "w": ii.get("width"), "h": ii.get("height")})
    # depicts (P180) Q5 via structured data
    mids = ",".join(f"M{r['pageid']}" for r in rows[-len(batch):])
    sd = get({"action": "wbgetentities", "ids": mids, "props": "claims"}) if mids else {"entities": {}}
    for r in rows[-len(batch):]:
        ent = sd.get("entities", {}).get(f"M{r['pageid']}", {})
        st = ent.get("statements") or ent.get("claims") or {}
        dep = [s.get("mainsnak", {}).get("datavalue", {}).get("value", {}).get("id") for s in (st.get("P180") or [])] if isinstance(st, dict) else []
        r["depicts_q5"] = "Q5" in dep
        r["has_depicts"] = bool(dep)
    time.sleep(0.5)
n = len(rows)
ok = [r for r in rows if r["licence_ok"]]
summary = {"categories": cats, "files": n, "licence_ok": len(ok),
           "licence_sa_or_other": n - len(ok),
           "licence_ok_with_people_category": sum(1 for r in ok if r["people_cats"]),
           "licence_ok_depicts_Q5": sum(1 for r in ok if r["depicts_q5"]),
           "licence_ok_without_any_depicts": sum(1 for r in ok if not r["has_depicts"]),
           "licence_ok_landscape_ge_1280w": sum(1 for r in ok if (r["w"] or 0) >= 1280 and (r["w"] or 0) > (r["h"] or 0)),
           "clean_candidates": sum(1 for r in ok if not r["people_cats"] and not r["depicts_q5"] and (r["w"] or 0) >= 1280 and (r["w"] or 0) > (r["h"] or 0))}
print(json.dumps(summary, indent=2))
print("people categories seen:", sorted({c for r in rows for c in r["people_cats"]})[:40])
json.dump(rows, open("/tmp/r2-commons/rows.json", "w", encoding="utf-8"), indent=1)
