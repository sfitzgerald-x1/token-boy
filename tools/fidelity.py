"""Teacher-forced comparison of the integer engine against the float model.
usage: fidelity.py ckpt tokenizer model.bin [model.bin ...]"""
import subprocess, sys
import numpy as np
from floatref import Checkpoint, Tokenizer, Model, generate
c = Checkpoint(sys.argv[1]); t = Tokenizer(sys.argv[2], c.vocab); m = Model(c)
PROMPTS = ["Once upon a time", "Tom and Mia went to the park.", "The little dog was sad", "One day, a big bear found a hat."]
N = 160
def lsm(a):
    a = a.astype(np.float64); a = a - a.max(1, keepdims=True); return a - np.log(np.exp(a).sum(1, keepdims=True))
seqs, refs = [], []
for i, p in enumerate(PROMPTS):
    s = generate(m, t.encode(p), N, 0.8, seed=i)
    seqs.append(s); refs.append(lsm(np.stack([m.forward(x, j) for j, x in enumerate(s)])))
nll = lambda lp, s: -lp[np.arange(len(s) - 1), s[1:]]
print(f"float      ppl {np.exp(np.concatenate([nll(r, s) for r, s in zip(refs, seqs)]).mean()):.3f}   ({sum(map(len, seqs))} tokens)")
for b in sys.argv[3:]:
    a, kl, nl = [], [], []
    for s, r in zip(seqs, refs):
        o = subprocess.run(["build/host", "eval", b], input=" ".join(map(str, s)).encode(), capture_output=True, check=True).stdout
        q = lsm(np.frombuffer(o, "<f4").reshape(len(s), c.vocab))
        a.append(q.argmax(1) == r.argmax(1)); kl.append((np.exp(r) * (r - q)).sum(1)); nl.append(nll(q, s))
    print(f"{b:24s} ppl {np.exp(np.concatenate(nl).mean()):.3f}  top1 agree {100*np.concatenate(a).mean():.1f}%  KL {np.concatenate(kl).mean():.4f}")
bad = 0
TX = PROMPTS + ["Hello, World! It's 5 o'clock.", "zebra xylophone  two spaces", "caf\u00e9 \u2019quote\u2019", "a", "What is your name?"]
for x in TX:
    o = subprocess.run(["build/host", "tok", sys.argv[3], x], capture_output=True, check=True).stdout
    bad += list(map(int, o.split())) != t.encode(x)
print(f"tokenizer mismatches: {bad}/{len(TX)}")
