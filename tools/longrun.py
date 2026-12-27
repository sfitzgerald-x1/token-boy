"""Run past the context limit in mGBA; require host parity and write per-token cycles.
usage: longrun.py ROM=TOKENS ..."""
import concurrent.futures as cf, re, subprocess, sys
def run(a):
    r, n = a.split("=")
    text = "Once upon a time"
    g = subprocess.run(["build/harness", f"out/{r}.gba", "until:1:600", f"want:{n}", "press:SELECT", "press:UP", "press:A", "until:5:60000", "report", f"cycles:out/cycles-{r}.csv"], capture_output=True, text=True)
    h = subprocess.run(["build/host", "gen", f"build/{r}.bin", text, n, "0", "x"], capture_output=True, text=True)
    a, b = re.search(r"hash (\w+)", g.stdout), re.search(r"hash (\w+)", h.stderr)
    ok = bool(a and b and a[1] == b[1])
    return ok, f"{'PASS' if ok else 'FAIL'} {r} {n} tokens, host {b and b[1]}, gba {g.stdout.strip()}{g.stderr.strip()}"
with cf.ThreadPoolExecutor(4) as ex: res = list(ex.map(run, sys.argv[1:]))
print("\n".join(m for _, m in res)); sys.exit(not all(o for o, _ in res))
