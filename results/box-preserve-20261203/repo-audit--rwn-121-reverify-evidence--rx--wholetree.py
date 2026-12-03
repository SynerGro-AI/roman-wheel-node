import sys, json; sys.path.insert(0,"/workspace/scripts")
from gatelib import ast_text_io_findings as F
repo=sys.argv[1]
r = json.load(open("rx-9dcdb4f.json",encoding="utf-8"))
for c in ("9dcdb4f","c9b1763"):
    f = F(repo, None, c)
    s = {f"{x['file']}:{x['line']}" for x in f}
    print(c, "AST whole-tree:", len(f), {k: sum(1 for x in f if x['rule']==k) for k in {x['rule'] for x in f}})
    if c=="9dcdb4f":
        new=set(r["new"]); print("  regex-new hits not in AST:", sorted(new-s)); print("  AST hits not in regex-new:", len(s-new)); 
        for x in f:
            if f"{x['file']}:{x['line']}" not in new: print("   ", x['file'], x['line'], x['text'][:110])
    else:
        for x in f: print("   ", x['rule'], x['file'], x['line'], x['text'][:110])
d = F(repo, "9dcdb4f", "c9b1763"); print("diff 9dcdb4f..c9b1763 findings:", len(d))
for x in d: print("   ", x)
