"""Rank the vocabulary by the probability mass the float model gives each token while writing stories.
Input for convert.py --head. usage: sample_tokens.py ckpt tokenizer out.npy seconds"""
import concurrent.futures as cf, os, sys, time
os.environ["VECLIB_MAXIMUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np
from floatref import Checkpoint, Model
def work(seed):
    c = Checkpoint(sys.argv[1]); m = Model(c); mass = np.zeros(c.vocab); n = 0
    rng, t0 = np.random.default_rng(seed), time.time()
    while time.time() - t0 < float(sys.argv[4]):
        t = 1
        for pos in range(c.seq):
            p = m.forward(t, pos).astype(np.float64); p = np.exp(p - p.max()); p /= p.sum()
            mass += p; n += 1
            t = int(rng.choice(c.vocab, p=p))
            if t in (1, 2): break
    return mass, n
if __name__ == "__main__":
    with cf.ProcessPoolExecutor(12) as ex: r = list(ex.map(work, range(12)))
    fit, held, n = sum(a for a, _ in r[:9]), sum(a for a, _ in r[9:]), sum(b for _, b in r)
    np.save(sys.argv[3], fit + held)
    o = np.argsort(-fit, kind="stable")
    print(f"{n} positions")
    for k in (2048, 3072, 4096, 6144, 8192, 12288): print(f"{k:6d} rows keep {100 * held[o[:k]].sum() / held.sum():.3f}% of held-out probability mass")
