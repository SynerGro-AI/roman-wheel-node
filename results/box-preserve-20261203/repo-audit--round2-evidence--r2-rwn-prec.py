import sys, tempfile, math, importlib.util
spec = importlib.util.spec_from_file_location("cb", "/tmp/r2-rwn/docs/rwn/convergence_baseline.py")
cb = importlib.util.module_from_spec(spec); spec.loader.exec_module(cb)
pool, probe = cb.load_rows(sys.argv[1])
print("labels in probe:", sorted({r['label'] for r in probe}))
def wilson_lo(k, n, z=1.96):
    if n == 0: return 0.0
    p = k/n; d = 1+z*z/n; c = p+z*z/(2*n); r = z*math.sqrt(p*(1-p)/n+z*z/(4*n*n)); return (c-r)/d
with tempfile.TemporaryDirectory() as t:
    for n, j in ((100,0),(266,0),(399,0),(399,1),(799,0)):
        _, node = cb.fit_peer(pool[j*n:(j+1)*n], f"p{n}{j}", t)
        d = cb.decide(node, probe)
        acc = [r for r, x in zip(probe, d) if x]
        tp = sum(1 for r in acc if r['label'] == 'SUPPORT')
        sup = sum(1 for r in probe if r['label'] == 'SUPPORT')
        print(f"n={n} slice={j}: accepts={len(acc)}/300 precision={tp}/{len(acc)}={tp/max(1,len(acc)):.3f} wilson95_lo={wilson_lo(tp,len(acc)):.3f} recall_of_SUPPORT={tp}/{sup}")
