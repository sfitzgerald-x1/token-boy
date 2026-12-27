"""Convert a llama2.c checkpoint + tokenizer into the ROM's model.bin (see src/model.h)."""
import argparse
import math
import os
import struct
import subprocess
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from floatref import Checkpoint, Tokenizer, Model, generate

HDR_SIZE = 256
ROPE_POS = 2048


def fit_exp(maxval, limit):
    return math.ceil(math.log2(maxval / limit))


class Blob:
    def __init__(self):
        self.parts, self.size = [], HDR_SIZE

    def add(self, b):
        off = self.size
        b = bytes(b)
        b += b"\0" * (-len(b) % 4)
        self.parts.append(b)
        self.size += len(b)
        return off


def pad(w, rm, cm):
    r, c = w.shape
    return np.pad(w, ((0, -r % rm), (0, -c % cm)))


def quant8(w):
    """4-row panels: ncols words (rows 0,2 biased by 128), then 4 s16 row scales."""
    w = pad(w, 4, 4)
    s = np.abs(w).max(1) / 127
    s[s == 0] = 1e-9
    q = np.clip(np.round(w / s[:, None]), -127, 127).astype(np.int32)
    # 24-bit accumulator lanes and the s32 (sum << 7) step both need this bound
    assert (np.abs(q).sum(1) * 127).max() < 1 << 23, "Q8 lane overflow"
    e = fit_exp(s.max(), 32767)
    rs = np.round(s / 2.0 ** e).astype("<i2")
    r, c = w.shape
    b = q.reshape(r // 4, 4, c).transpose(0, 2, 1).copy()
    b[:, :, 0::2] += 128
    b = (b & 255).astype("u1").reshape(r // 4, -1)
    data = np.concatenate([b, rs.reshape(-1, 4).view("u1").reshape(r // 4, -1)], 1)
    err = q * s[:, None] - w
    return data.tobytes(), r, c, e, err


def quant4(w):
    """8-row panels of 32-column groups: 32 words of biased nibbles, then 8 s16 scales."""
    w = pad(w, 8, 32)
    r, c = w.shape
    g = w.reshape(r, c // 32, 32)
    ix = np.abs(g).argmax(2)
    ext = np.take_along_axis(g, ix[..., None], 2)[..., 0]
    best_e = np.full(ext.shape, np.inf, np.float32)
    best_s = np.full(ext.shape, 1e-9, np.float32)
    for div in (-8.5, -8.0, -7.5, -7.0, -6.5, -6.0, 7.5, 7.0):
        s = np.where(ext == 0, 1e-9, ext / div).astype(np.float32)
        q = np.clip(np.round(g / s[..., None]), -8, 7)
        den = (q * q).sum(2)
        s = np.where(den > 0, (g * q).sum(2) / np.maximum(den, 1), s)
        s = np.where(np.abs(s) < 1e-9, 1e-9, s)
        q = np.clip(np.round(g / s[..., None]), -8, 7)
        er = ((q * s[..., None] - g) ** 2).sum(2)
        m = er < best_e
        best_e, best_s = np.where(m, er, best_e), np.where(m, s, best_s)
    q = np.clip(np.round(g / best_s[..., None]), -8, 7).astype(np.int32)
    # accumulators are s32: worst case sum_g |gs| * sum|q| * 127 must fit
    worst = (np.abs(best_s) * np.abs(q).sum(2) * 127).sum(1).max()
    e = max(fit_exp(np.abs(best_s).max(), 16383), fit_exp(worst, 2.0 ** 31 * 0.99))
    gs = np.round(best_s / 2.0 ** e).astype("<i2")
    G = c // 32
    qp = (q + 8).reshape(r // 8, 8, G, 32).astype(np.uint32)
    words = np.zeros((r // 8, G, 32), "<u4")
    for k in range(8):
        words |= qp[:, k] << np.uint32(4 * k)
    sc = gs.reshape(r // 8, 8, G).transpose(0, 2, 1)[:, :, [0, 4, 1, 5, 2, 6, 3, 7]].copy()
    data = np.concatenate([words.view("u1").reshape(r // 8, G, 128),
                           np.ascontiguousarray(sc).view("u1").reshape(r // 8, G, 16)], 2)
    err = (q * best_s[..., None] - g).reshape(r, c)
    return data.tobytes(), r, c, e, err


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt"), ap.add_argument("tok"), ap.add_argument("out")
    ap.add_argument("--name", required=True)
    ap.add_argument("--wbits", type=int, choices=(4, 8), default=8)
    ap.add_argument("--kvbits", type=int, choices=(4, 8), default=8)
    ap.add_argument("--head", help="u16 token ids to keep as output candidates, best first (default: all)")
    ap.add_argument("--host", default="build/host")
    ap.add_argument("--rep", type=float, default=0, help="repetition penalty")
    ap.add_argument("--no-pin", action="store_true", help="let the KV ring overwrite the prompt prefix")
    a = ap.parse_args()
    if os.path.isdir(a.ckpt):
        from hf import HFCheckpoint, BPE, prompt, PRE, POST
        qa = True
        c, tk = HFCheckpoint(a.ckpt), BPE(a.ckpt)
        calib = tk.encode(prompt("Tell me about the history of science."))
    else:
        qa = False
        c = Checkpoint(a.ckpt)
        tk = Tokenizer(a.tok, c.vocab)
        calib = tk.encode("Once upon a time")
    assert c.shared, "separate output head not supported"
    assert c.vocab % 32 == 0
    assert c.dim <= 512 and 2 * c.dim <= c.hidden <= 1408 and c.seq <= 512 and c.hd <= 64 and c.vocab <= 32768, "exceeds src/engine.c buffer limits"
    blob, quant = Blob(), quant8 if a.wbits == 8 else quant4

    def tensor(w):
        d, r, col, e, err = quant(w)
        snr.append(10 * np.log10((w ** 2).sum() / (err ** 2).sum()))
        return struct.pack("<IHHhH", blob.add(d), r, col, e, a.wbits)

    def vec(w):
        e = fit_exp(np.abs(w).max(), 32767)
        return struct.pack("<IHHhH", blob.add(np.round(w / 2.0 ** e).astype("<i2").tobytes()), 1, len(w), e, 16)

    snr = []
    layers = b""
    for l in range(c.layers):
        layers += (vec(c.rms_att[l]) + tensor(c.wq[l]) + tensor(c.wk[l]) + tensor(c.wv[l]) + tensor(c.wo[l])
                   + vec(c.rms_ffn[l]) + tensor(c.w1[l]) + tensor(c.w2[l]) + tensor(c.w3[l]))
    head = np.fromfile(a.head, "<u2") if a.head else np.arange(c.vocab, dtype="<u2")
    assert len(head) % 32 == 0 and len(set(head.tolist())) == len(head) and (2 if qa else 1) in head
    rowtok = np.concatenate([head, np.setdiff1d(np.arange(c.vocab), head)]).astype("<u2")
    tokrow = np.empty(c.vocab, "<u2")
    tokrow[rowtok] = np.arange(c.vocab)
    emb, fin = tensor(c.emb[rowtok]), vec(c.rms_final)
    off_layers = blob.add(layers)

    # calibrate KV step exponents on text the model writes itself
    m = Model(c)
    generate(m, calib, min(c.seq, 160), 0.8, seed=1)
    qmax = 127 if a.kvbits == 8 else 7
    kexp, vexp = (fit_exp(1.6 * v / qmax, 32767) for v in (m.kmax, m.vmax))

    th = np.arange(ROPE_POS)[:, None] / 10000.0 ** (np.arange(0, c.hd, 2) / c.hd)
    rope = np.stack([np.cos(th), np.sin(th)], 2)
    off_rope = blob.add(np.round(rope * 16384).astype("<i2").tobytes())

    ofs = np.cumsum([0] + [len(t) for t in tk.toks]).astype("<u4")
    off_ofs, off_str = blob.add(ofs.tobytes()), blob.add(b"".join(tk.toks))
    order = np.argsort(np.array(tk.scores), kind="stable")
    rank = np.empty(c.vocab, "<u2")
    sc = np.array(tk.scores)[order]
    rank[order] = np.concatenate([[0], np.cumsum(sc[1:] != sc[:-1])])
    off_rank = blob.add(rank.tobytes())
    srt = sorted(range(c.vocab), key=lambda i: (tk.toks[i], i))
    off_sort = blob.add(np.array(srt, "<u2").tobytes())

    ext = struct.pack("<3I", len(head), blob.add(rowtok.tobytes()), blob.add(tokrow.tobytes()))
    pre, post = (tk.encode(PRE), tk.encode(POST)) if qa else ([], [])
    left = np.full(c.vocab, 0xFFFF, "<u2")
    if qa:
        for (x, y) in tk.rank:
            left[tk.vocab[x + y]] = tk.vocab[x]
    ext += struct.pack("<4H7I", int(qa), 0 if a.no_pin else len(pre), len(pre), len(post), round(a.rep * 65536),
                       blob.add(np.array(pre, "<u2").tobytes()), 0, blob.add(np.array(post, "<u2").tobytes()),
                       blob.add(left.tobytes()) if qa else 0, 0, 0)
    h = struct.pack("<4sII20s12H2h6I", b"GLM1", 1, blob.size, a.name.encode()[:19],
                    c.dim, c.hidden, c.layers, c.heads, c.kv_heads, c.hd, c.vocab, c.seq,
                    a.wbits, a.kvbits, ROPE_POS, max(map(len, tk.toks)),
                    kexp, vexp, off_layers, off_rope, off_ofs, off_str, off_rank, off_sort) + emb + fin + ext
    assert len(h) <= HDR_SIZE
    with open(a.out, "wb") as f:
        f.write(h.ljust(HDR_SIZE, b"\0"))
        f.writelines(blob.parts)
    if qa:  # the integer engine itself computes the prefix, so the ROM resumes from bit-identical state
        r = subprocess.run([a.host, "prefix", a.out], capture_output=True, check=True).stdout
        assert len(r) == len(pre) * c.layers * c.kv_heads * (4 + 2 * c.hd) + 4
        with open(a.out, "r+b") as f:
            f.seek(0, 2)
            off = f.tell()
            f.write(r[:-4])
            blob.size += len(r) - 4
            base = len(h) - len(ext) + 12  # style
            f.seek(base + 16), f.write(struct.pack("<I", off))
            f.seek(base + 28), f.write(r[-4:])
            f.seek(8), f.write(struct.pack("<I", blob.size))
    print(f"{a.out}: {blob.size/1e6:.2f} MB  weight SNR min {min(snr):.1f} dB mean {np.mean(snr):.1f} dB  "
          f"|k|<{m.kmax:.2f} |v|<{m.vmax:.2f} |x|<{m.xmax:.1f}")


if __name__ == "__main__":
    main()
