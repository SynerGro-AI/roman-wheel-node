import sys; sys.path.insert(0,"/workspace/scripts")
from gatelib import text_io_violations as V
C = [
 ('open(p)',1), ('open(p, "r")',1), ('open(p, encoding="utf-8")',0),
 ('open(os.path.join(a, f(g(h(b)))), encoding="utf-8")',0), ('open(os.path.join(a, b))',1),
 ('open(p, "rb")',0), ('open(p, "wb")',0), ('open(p, mode="rb")',0), ("open(p, 'ab+')",0), ('open(p,"r+b")',0),('open(f(p), "rb")',0),
 ('open(p, "r")  # encoding= later',1), ('open(p)  # "rb"',1), ('open(p, "w"); x = dict(encoding="x")',1),
 ('open("a)b", encoding="utf-8")',0), ('open("a(b", encoding="utf-8")',0), ('open("a)b")',1),
 ('open(p, **kw)',1), ('open(p, **kw, encoding="utf-8")',0),
 ('open(p, "rb" if b else "r")',1), ('open(p, "rb" if b else "wb")',0), ('open(p, mode)',1),
 ('Path(p).open()',1), ('Path(p).open(encoding="utf-8")',0), ('Path(p).open("rb")',0), ('Path(p).open("r", -1, "utf-8")',0),
 ('io.open(p)',1), ('codecs.open(p)',1), ('codecs.open(p, "r", "utf-8")',0), ('builtins.open(p)',1),
 ('p.read_text()',1), ('p.read_text("utf-8")',0), ('p.write_text(s)',1), ('p.write_text(s, encoding="utf-8")',0),
 ('reopen(p)',0), ('my_open(p)',0), ('s = "call open(x) here"',0), ('# open(p)',0),
 ('open(p, "r", -1, "utf-8")',0), ('open(p, encoding=None)',1), ('open(p, "rt")',1), ('open(p, "br")',0),
 ('with open(\n    p,\n    encoding="utf-8",\n) as f: pass',0), ('with open(\n    p,\n    "w",  # encoding= TODO\n) as f: pass',1),
 ('gzip.open(p)',0), ('gzip.open(p, "rt")',1), ('gzip.open(p, "rt", encoding="utf-8")',0),
 ('os.open(p, os.O_RDONLY)',0), ('zipfile.ZipFile(p).open("x")',1), ('zf.open("x")',0),
 ('subprocess.run(c, text=True)',1), ('subprocess.run(c, text=True, encoding="utf-8")',0),
 ('open(p, newline="", encoding="utf-8")',0),
]
bad=0
for src,want in C:
    got = 1 if V(src) else 0
    if got!=want: bad+=1; print("WRONG", "FN" if want else "FP", repr(src))
print(f"ast: {bad} wrong of {len(C)}")
