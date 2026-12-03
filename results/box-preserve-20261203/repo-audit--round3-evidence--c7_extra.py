import shutil, subprocess, sys, tempfile, hashlib
from pathlib import Path
SRC = Path(sys.argv[1]); FX="tests/fixtures/lesson_pack"; S="tools/lesson_pack_vectors.py"
def run(mut, flags):
    with tempfile.TemporaryDirectory() as td:
        r=Path(td)
        for d in ("tools","docs",FX): shutil.copytree(SRC/d, r/d)
        mut(r); p=subprocess.run([sys.executable,*flags,str(r/S),"--check"],capture_output=True,text=True)
        return p.returncode,(p.stderr or p.stdout).strip().replace(td,"<tmp>")[:110]
def sub(rel,a,b):
    def f(r):
        p=r/rel; s=p.read_text(encoding="utf-8"); assert s.count(a)==1,(a,s.count(a)); p.write_text(s.replace(a,b),encoding="utf-8")
    return f
cases=[("extra subdir", lambda r:(r/FX/"sub").mkdir()),
 ("hidden .DS_Store", lambda r:(r/FX/".DS_Store").write_bytes(b"")),
 ("script: drop lax-equation proof (should still pass -> proof is guard only)", sub(S,'        if not lax_equation_holds(p[8:40], p[-64:], PACK_DOMAIN + p[:-64]):\n','        if False:\n')),
 ("script: PACK_DOMAIN without NUL", sub(S,'PACK_DOMAIN = b"seraphina/lesson-pack/v1\\0"','PACK_DOMAIN = b"seraphina/lesson-pack/v1"')),
 ("script: CHALLENGE_DOMAIN without NUL", sub(S,'CHALLENGE_DOMAIN = b"seraphina/lan-challenge/v1\\0"','CHALLENGE_DOMAIN = b"seraphina/lan-challenge/v1"')),
 ("doc: drop 'including the trailing NUL' on beacon", sub("docs/LESSON_PACK.md","`seraphina/lan-beacon/v1\\0`: 24 bytes including the trailing NUL","`seraphina/lan-beacon/v1\\0`: 24 bytes")),
 ("vectors.json: change max_pack_bytes", sub(FX+"/vectors.json",'"max_pack_bytes": 8953','"max_pack_bytes": 8954')),
]
for fl in ([],["-O"],["-OO"]):
    for n,m in cases: print(" ".join(fl) or "plain","|",n,"|",*run(m,fl))
# non-canonical key fixture feasibility
sys.path.insert(0,str(SRC/"tools")); import lesson_pack_vectors as v
pk=(v.P+1).to_bytes(32,"little")  # y = p+1 -> identity if reduced mod p
b=v.body(pk,1,1792800000,[("ai.set_layer_blend",2500,12)])
s=int.from_bytes(hashlib.sha512(b"nc key").digest(),"little")%v.L
p=b+v.pt_encode(v.pt_mul(s,v.BASE))+s.to_bytes(32,"little")
print("noncanonical-identity key pack: verify() ->", v.verify(p))
# lax verifier that reduces y mod p: A=identity so [k]A=identity; equation [S]B==R
print("lax(mod-p) equation holds:", v.pt_eq(v.pt_mul(s,v.BASE), v.pt_decode(p[-64:-32])[0]))
