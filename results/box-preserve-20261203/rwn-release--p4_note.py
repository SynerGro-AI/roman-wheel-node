import sys, time
p = "/workspace/rwn-release/p4_STATUS.md"
line = f"- {time.strftime('%Y-%m-%d %H:%M %Z')}: {' '.join(sys.argv[1:])}\n"
s = open(p).read()
i = s.find("## judge run")
s = s + line if i < 0 else s[:i] + line + s[i:]
open(p, "w").write(s)
