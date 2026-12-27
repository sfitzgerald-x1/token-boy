"""Per-function cycle profile. usage: profile.py profile.csv build/gba/rom.elf"""
import os, bisect, collections, subprocess, sys
nm = subprocess.run([os.environ.get("LLVM", "/opt/homebrew/opt/llvm/bin") + "/llvm-nm", "-n", sys.argv[2]], capture_output=True, text=True, check=True).stdout
syms = [(int(a, 16), n) for a, t, n in (l.split() for l in nm.splitlines()) if t in "tT" and not n.startswith("$")]
at, c = [s[0] for s in syms], collections.Counter()
for l in open(sys.argv[1]):
    pc, n = map(int, l.split(","))
    c[syms[bisect.bisect_right(at, pc) - 1][1] + (" [ROM]" if pc >> 24 == 8 else "")] += n
tot = sum(c.values())
for n, v in c.most_common(22): print(f"{100*v/tot:5.1f}%  {v:>10}  {n}")
