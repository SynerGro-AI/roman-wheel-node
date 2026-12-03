import re, ast, sys, struct, hashlib
from pathlib import Path
R = Path(sys.argv[1]); doc = (R/"docs/LESSON_PACK.md").read_text(encoding="utf-8")
src = (R/"tools/lesson_pack_vectors.py").read_text(encoding="utf-8")
print("== domains in doc (backticked, ending \\0)")
for m in sorted(set(re.findall(r"`(seraphina[^`]*?)\\0`", doc))):
    s = m; print(f"  {s!r}: no-NUL {len(s.encode())}, with-NUL {len((s+chr(0)).encode())}")
print("== domains in code (byte literals)")
tree = ast.parse(src)
for n in ast.walk(tree):
    if isinstance(n, ast.Assign) and isinstance(n.value, ast.Constant) and isinstance(n.value.value, bytes) and n.value.value.startswith(b"seraphina"):
        v = n.value.value; print(f"  {n.targets[0].id}={v!r}: len {len(v)}, ends NUL {v.endswith(b'\0')}, no-NUL {len(v.rstrip(b'\0'))}")
print("== count statements in doc")
for m in re.finditer(r"`(seraphina[^`]*)`: (\d+) bytes including the trailing NUL[^\n]*\n?[^\n]*", doc):
    print("  line", doc[:m.start()].count("\n")+1, m.group(1), m.group(2))
print("== open() / read_text / write_text without encoding")
for i, l in enumerate(src.splitlines(), 1):
    if re.search(r"\bopen\(|read_text\(|write_text\(", l) and "encoding=" not in l: print("  MISSING", i, l.strip())
# Strict verifiers
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
from cryptography.exceptions import InvalidSignature
import nacl.bindings as nb
D = b"seraphina/lesson-pack/v1\0"
FX = R/"tests/fixtures/lesson_pack"
L = 2**252 + 27742317777372353535851937790883648493
print("== fixture | OpenSSL | libsodium(strict) | S<L | created%86400")
for f in sorted(FX.glob("*.bin")):
    if f.name.startswith("beacon"): continue
    p = f.read_bytes(); pk, sig, msg = p[8:40], p[-64:], D + p[:-64]
    try: Ed25519PublicKey.from_public_bytes(pk).verify(sig, msg); o = "accept"
    except (InvalidSignature, ValueError) as e: o = "reject"
    try: nb.crypto_sign_open(sig + msg, pk); s = "accept"
    except Exception as e: s = "reject"
    print(f"  {f.name:32} {o:7} {s:7} {int.from_bytes(sig[32:],'little')<L} {struct.unpack_from('<Q',p,48)[0]%86400}")
