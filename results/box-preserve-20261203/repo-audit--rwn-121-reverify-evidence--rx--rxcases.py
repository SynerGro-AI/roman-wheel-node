import re, sys
sys.path.insert(0, "/workspace/scripts")
_ARG = r"(?:[^()]|\((?:[^()]|\([^()]*\))*\))"
NEW = r"(?<![\w.])open\((?!" + _ARG + r"*?encoding=)(?!" + _ARG + r"*?['\"][rwax+]*b[rwax+]*['\"])"
OLD = r"(?<![\w.])open\((?![^)]*encoding=)(?![^)]*['\"][rwax+]*b)"
# (line, should_flag)  -- line-based: the diff grep sees ONE line at a time
CASES = [
 ('open(p)', True),
 ('open(p, "r")', True),
 ('open(p, encoding="utf-8")', False),
 ('open(os.path.join(a, b), encoding="utf-8")', False),
 ('open(os.path.join(a, f(b)), encoding="utf-8")', False),
 ('open(os.path.join(a, f(g(b))), encoding="utf-8")', False),          # 3-deep nest
 ('open(os.path.join(a, f(g(h(b)))), encoding="utf-8")', False),       # 4-deep nest
 ('open(os.path.join(a, b))', True),
 ('open(os.path.join(a, b), "w")', True),
 ('open(p, "rb")', False), ('open(p, "wb")', False), ('open(p, mode="rb")', False), ("open(p, 'ab+')", False),
 ('open(p, "r+b")', False),
 ('open(f(p), "rb")', False),
 ('open(p, "r")  # encoding= later', True),           # comment contains encoding=
 ('open(p)  # "rb"', True),                           # comment contains "rb"
 ('open(p, "w"); x = dict(encoding="x")', True),      # encoding= in a later call on same line
 ('open(p, "w"); g("rb")', True),                     # "rb" string later on same line
 ('open("a)b", encoding="utf-8")', False),            # ) inside a string
 ('open("a(b", encoding="utf-8")', False),            # ( inside a string
 ('open("a)b")', True),
 ('open(p, **kw)', None),                             # unknown: kwargs may carry encoding
 ('open(p, **{"encoding": "utf-8"})', False),
 ('open(p, "rb" if b else "r")', True),               # conditional text mode
 ('open(p, mode)', True),                             # mode unknown -> text by default must flag
 ('Path(p).open()', True),                            # method call, text mode
 ('Path(p).open(encoding="utf-8")', False),
 ('Path(p).open("rb")', False),
 ('io.open(p)', True), ('codecs.open(p)', True), ('codecs.open(p, "r", "utf-8")', False),
 ('builtins.open(p)', True),
 ('p.read_text()', True), ('p.write_text(s)', True),
 ('reopen(p)', False), ('my_open(p)', False),
 ('with open(', True),                                # multi-line call, first line only
 ('s = "call open(x) here"', False),                  # inside a string literal
 ('# open(p)', False),                                # comment
 ('open(p, "r", -1, "utf-8")', False),                # positional encoding
 ('open(p, encoding=None)', True),                    # explicit None = locale
 ('open(p, "rt")', True),
 ('open(p, "br")', False),
 ('open(p, newline="", encoding="utf-8")', False),
]
def ev(rx):
    bad = []
    for line, want in CASES:
        got = bool(re.search(rx, line))
        if want is None: continue
        if got != want: bad.append((line, "FN" if want else "FP"))
    return bad
for name, rx in (("orig", OLD), ("new", NEW)):
    b = ev(rx)
    print(f"{name}: {len(b)} wrong of {sum(w is not None for _,w in CASES)}")
    for l, k in b: print(f"   {k}: {l}")
