"""Run each ROM's benchmark in mGBA and require the same hidden-state hash as the host engine."""
import concurrent.futures as cf, re, subprocess, sys
def run(r):
    n, text = 8 if "15M" in r else 64, "Once upon a time"
    g = subprocess.run(["build/harness", f"out/{r}.gba", "until:1:600", "press:SELECT", "press:UP", "press:A", "until:5:30000", f"shot:out/shots/bench-{r}.png", "report"], capture_output=True, text=True)
    h = subprocess.run(["build/host", "gen", f"build/{r}.bin", text, str(n), "0"], capture_output=True, text=True)
    a, b = re.search(r"hash (\w+)", g.stdout), re.search(r"hash (\w+)", h.stderr)
    ok = bool(a and b and a[1] == b[1] and f"ntok {n} " in g.stdout)
    return ok, f"{'PASS' if ok else 'FAIL'} {r:16s} host {b and b[1]}  gba {g.stdout.strip()} {g.stderr.strip()}"
with cf.ThreadPoolExecutor(4) as ex: res = list(ex.map(run, sys.argv[1:]))
print("\n".join(m for _, m in res)); sys.exit(not all(o for o, _ in res))
