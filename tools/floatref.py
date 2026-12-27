"""Float reference for llama2.c checkpoints: loader, tokenizer, KV-cached forward."""
import struct
import numpy as np


class Checkpoint:
    def __init__(self, path):
        raw = open(path, "rb").read()
        d, h, l, nh, nkv, v, seq = struct.unpack("7i", raw[:28])
        self.dim, self.hidden, self.layers, self.heads, self.kv_heads = d, h, l, nh, nkv
        self.shared, self.vocab, self.seq = v > 0, abs(v), seq
        self.hd = d // nh
        kvd = self.kvd = self.hd * nkv
        f = np.frombuffer(raw, dtype="<f4", offset=28)
        self._p = 0

        def take(*shape):
            n = int(np.prod(shape))
            a = f[self._p:self._p + n].reshape(shape)
            self._p += n
            return a

        v = self.vocab
        self.emb = take(v, d)
        self.rms_att = take(l, d)
        self.wq, self.wk, self.wv, self.wo = take(l, d, d), take(l, kvd, d), take(l, kvd, d), take(l, d, d)
        self.rms_ffn = take(l, d)
        self.w1, self.w2, self.w3 = take(l, h, d), take(l, d, h), take(l, h, d)
        self.rms_final = take(d)
        self._p += seq * self.hd  # legacy precomputed rope tables
        self.out = self.emb if self.shared else take(v, d)
        assert self._p == f.size, (self._p, f.size)


class Tokenizer:
    def __init__(self, path, vocab):
        raw = open(path, "rb").read()
        self.maxlen, p = struct.unpack("i", raw[:4])[0], 4
        self.scores, self.toks = [], []
        for _ in range(vocab):
            s, n = struct.unpack("fi", raw[p:p + 8])
            self.scores.append(s)
            self.toks.append(raw[p + 8:p + 8 + n])
            p += 8 + n
        self.index = {}
        for i, t in enumerate(self.toks):
            self.index.setdefault(t, i)

    def encode(self, text, bos=True):
        ids = []
        text = " " + text if text else text
        for ch in text:
            b = ch.encode()
            ids += [self.index[b]] if b in self.index else [x + 3 for x in b]
        while True:
            best = None
            for i in range(len(ids) - 1):
                j = self.index.get(self.toks[ids[i]] + self.toks[ids[i + 1]])
                if j is not None and (best is None or self.scores[j] > best[0]):
                    best = (self.scores[j], i, j)
            if best is None:
                break
            ids[best[1]:best[1] + 2] = [best[2]]
        return ([1] if bos else []) + ids

    def decode(self, prev, t):
        s = self.toks[t]
        if prev == 1 and s[:1] == b" ":
            s = s[1:]
        if len(s) == 6 and s[:3] == b"<0x":
            s = bytes([int(s[3:5], 16)])
        return s


def rms(x, w):
    return x * w / np.sqrt(np.mean(x * x) + 1e-5)


class Model:
    def __init__(self, ck):
        self.c = ck
        self.reset()

    def reset(self):
        c = self.c
        self.K = np.zeros((c.layers, c.kv_heads, c.seq, c.hd), np.float32)
        self.V = np.zeros_like(self.K)
        self.kmax = self.vmax = self.xmax = 0.0

    def forward(self, tok, pos):
        c, hd = self.c, self.c.hd
        th = pos / 10000.0 ** (np.arange(0, hd, 2) / hd)
        cs, sn = np.cos(th).astype("f4"), np.sin(th).astype("f4")

        def rot(a):
            o = np.empty_like(a)
            o[:, 0::2] = a[:, 0::2] * cs - a[:, 1::2] * sn
            o[:, 1::2] = a[:, 0::2] * sn + a[:, 1::2] * cs
            return o

        rep = c.heads // c.kv_heads
        x = c.emb[tok].copy()
        for l in range(c.layers):
            h = rms(x, c.rms_att[l])
            q = rot((c.wq[l] @ h).reshape(c.heads, hd))
            k = rot((c.wk[l] @ h).reshape(c.kv_heads, hd))
            v = (c.wv[l] @ h).reshape(c.kv_heads, hd)
            self.K[l, :, pos], self.V[l, :, pos] = k, v
            self.kmax = max(self.kmax, float(np.abs(k).max()))
            self.vmax = max(self.vmax, float(np.abs(v).max()))
            o = np.empty((c.heads, hd), np.float32)
            for i in range(c.heads):
                s = self.K[l, i // rep, :pos + 1] @ q[i] / np.sqrt(hd)
                p = np.exp(s - s.max())
                o[i] = (p / p.sum()) @ self.V[l, i // rep, :pos + 1]
            x = x + c.wo[l] @ o.reshape(-1)
            h = rms(x, c.rms_ffn[l])
            a = c.w1[l] @ h
            x = x + c.w2[l] @ (a / (1 + np.exp(-a)) * (c.w3[l] @ h))
            self.xmax = max(self.xmax, float(np.abs(x).max()))
        return c.out @ rms(x, c.rms_final)


def generate(m, toks, n, temp=0.0, topk=32, seed=0):
    """Continue toks to at most n tokens total, stopping at BOS/EOS."""
    rng = np.random.default_rng(seed)
    toks = list(toks)
    pos = 0
    while pos < n - 1:
        lg = m.forward(toks[pos], pos)
        pos += 1
        if pos < len(toks):
            continue
        if temp == 0:
            t = int(lg.argmax())
        else:
            ix = np.argpartition(-lg, topk)[:topk]
            p = np.exp((lg[ix] - lg[ix].max()) / temp)
            t = int(rng.choice(ix, p=p / p.sum()))
        if t in (1, 2):
            break
        toks.append(t)
    return toks
