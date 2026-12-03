import sys, os, json, tempfile, importlib.util
spec = importlib.util.spec_from_file_location("cb", "/tmp/r2-rwn/docs/rwn/convergence_baseline.py")
cb = importlib.util.module_from_spec(spec); spec.loader.exec_module(cb)
pool, probe = cb.load_rows(sys.argv[1])
with tempfile.TemporaryDirectory() as t:
    for n in (100, 399, 799):
        prof = cb.FIT.fit_profile(pool[:n], cb.SRCS, folds=5, K=40, pool_note=f"{n} rows")
        doc = cb.FIT.build_policy({"local": prof}, version="sz", default_profile="local")
        p = os.path.join(t, f"{n}.json"); cb.FIT.write_policy(doc, p)
        print(n, "rows -> policy bytes", os.path.getsize(p), "top keys", sorted(doc)[:8])
    # copy attack: identical rows on 3 "peers" -> identical decisions
    _, a = cb.fit_peer(pool[:399], "c1", t); _, b = cb.fit_peer(pool[:399], "c2", t)
    da, db = cb.decide(a, probe[:100]), cb.decide(b, probe[:100])
    print("same 399 rows on two peers: agreement", sum(x==y for x,y in zip(da,db))/100, "accepts", sum(da))
    # overlapping data: 3 peers sharing 75% of rows
    import itertools
    peers=[]
    for j in range(3):
        rows = pool[:300] + pool[300+j*100:400+j*100]
        thr, node = cb.fit_peer(rows, f"ov{j}", t); peers.append((thr, cb.decide(node, probe[:100])))
    ps=[cb.pair(x,y) for x,y in itertools.combinations(peers,2)]
    print("3 peers, 400 rows each, 75% shared: min agree", min(p['agree'] for p in ps), "min jaccard", round(min(p['jaccard'] for p in ps),3), "accepts", [sum(d) for _,d in peers])
