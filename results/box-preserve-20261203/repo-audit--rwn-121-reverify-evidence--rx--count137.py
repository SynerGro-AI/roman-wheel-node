import re, subprocess, sys
_ARG = r"(?:[^()]|\((?:[^()]|\([^()]*\))*\))"
NEW = r"(?<![\w.])open\((?!" + _ARG + r"*?encoding=)(?!" + _ARG + r"*?['\"][rwax+]*b[rwax+]*['\"])"
OLD = r"(?<![\w.])open\((?![^)]*encoding=)(?![^)]*['\"][rwax+]*b)"
repo, commit = sys.argv[1], sys.argv[2]
files = subprocess.run(["git","ls-tree","-r","--name-only",commit],cwd=repo,capture_output=True,text=True,encoding="utf-8").stdout.split()
res = {"old":set(),"new":set()}
for f in files:
    if not f.endswith(".py"): continue
    src = subprocess.run(["git","show",f"{commit}:{f}"],cwd=repo,capture_output=True,text=True,encoding="utf-8").stdout
    for i,l in enumerate(src.splitlines(),1):
        for k,rx in (("old",OLD),("new",NEW)):
            if re.search(rx,l): res[k].add(f"{f}:{i}")
for k,v in res.items(): print(k,len(v))
print("old-only", sorted(res["old"]-res["new"])[:200])
print("new-only", sorted(res["new"]-res["old"]))
import json; json.dump({k:sorted(v) for k,v in res.items()}, open(sys.argv[3],"w",encoding="utf-8"))
