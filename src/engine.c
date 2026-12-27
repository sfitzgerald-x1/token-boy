// Llama-style transformer in integer arithmetic. Compiled unchanged for host and GBA.
// Activations are Q16 s32. Matrix inputs are quantized per vector to s8 range with a
// pseudo-float scale. Nothing here uses floating point or 64-bit division.
#include "engine.h"

extern const u16 exp_tab[1536], sig_tab[2048];
extern u32 rcp_tab[128]; // writable so it lands in IWRAM
Engine eng;
void (*engine_progress)(int, int);

// ---- pseudo-float: value = m * 2^e, m in [2^30, 2^31) ----
typedef struct { u32 m; int e; } sf;

static inline int clz32(u32 v) {
    int n = 0;
    if (!(v >> 16)) { n += 16; v <<= 16; }
    if (!(v >> 24)) { n += 8; v <<= 8; }
    if (!(v >> 28)) { n += 4; v <<= 4; }
    if (!(v >> 30)) { n += 2; v <<= 2; }
    return v >> 31 ? n : n + 1;
}
// 2^32 / d for d in [2^15, 2^16), good to about 2^-17: table seed plus one Newton step
static inline u32 recip16(u32 d) {
    u32 r = rcp_tab[(d >> 8) - 128];
    return r + (s32)((s64)(s32)r * (s32)(0u - d * r) >> 32);
}
IWRAM_CODE static sf sf_norm(u32 m, int e) {
    if (!m) return (sf){1u << 30, -200};
    int s = clz32(m) - 1;
    return s >= 0 ? (sf){m << s, e - s} : (sf){m >> 1, e + 1};
}
IWRAM_CODE static sf sf_mul(sf a, sf b) { return sf_norm((u32)((u64)a.m * b.m >> 30), a.e + b.e + 30); }
IWRAM_CODE static sf sf_recip(sf a) { return sf_norm(recip16(a.m >> 15), -47 - a.e); }
IWRAM_CODE static u32 isqrt(u32 v) {
    u32 r = 0, b = 1u << 30;
    while (b > v) b >>= 2;
    for (; b; b >>= 2) {
        if (v >= r + b) { v -= r + b; r = (r >> 1) + b; } else r >>= 1;
    }
    return r;
}
static sf sf_sqrt(sf a) {
    if (a.e & 1) { a.m <<= 1; a.e--; } // m < 2^32 still fits
    return sf_norm(isqrt(a.m), a.e / 2);
}

static inline s32 mulhi(s32 a, s32 b) { return (s32)((s64)a * b >> 32); }
// Signed shift split into a right and a left count, so the inner loops stay branch-free.
// Attention scores really do need the left shift: |k| reaches ~30 in stories260K.
typedef struct { int r, l; } Sh;
static inline Sh sh_of(int s) { return s < 0 ? (Sh){0, -s} : (Sh){s > 31 ? 31 : s, 0}; }
static inline s32 sh_do(s32 v, Sh s) { return (s32)((u32)(v >> s.r) << s.l); }
static inline s32 shr(s32 v, int s) { return s > 31 ? v >> 31 : s >= 0 ? v >> s : v << -s; }

// ---- working memory (IWRAM) ----
static s32 x[MAX_DIM], xa[MAX_DIM];
static s32 hb[MAX_HIDDEN + 8]; // FFN hidden state; during attention its two halves hold queries and keys
static s32 qx[MAX_HIDDEN + 32];
static s32 sc[MAX_CTX + 8];
static u32 corr4[MAX_HIDDEN / 32 + 1];

// ---- KV cache ----
#define MAX_BLOCKS 48   // layers * kv_heads
static u32 *kblk[MAX_BLOCKS], *vblk[MAX_BLOCKS];
static u16 *kstep, *vstep; // [layer*kv_heads][slot]

static int kv_place(int ctx, u8 *ew, u8 *vr) {
    const Model *m = eng.m;
    u32 blk = (u32)ctx * m->head_dim * m->kvbits / 8, nb = m->layers * m->kv_heads;
    u32 eleft = KV_EWRAM_BYTES, vleft = KV_VRAM_BYTES, steps = nb * ctx * 2;
    if (steps * 2 > eleft) return 0;
    kstep = (u16 *)ew; vstep = (u16 *)(ew + steps); // hot scales stay in EWRAM
    ew += steps * 2; eleft -= steps * 2;
    for (u32 i = 0; i < nb * 2; i++) {
        u32 *p;
        if (blk <= eleft) { p = (u32 *)ew; ew += blk; eleft -= blk; }
        else if (blk <= vleft) { p = (u32 *)vr; vr += blk; vleft -= blk; }
        else return 0;
        if (i < nb) kblk[i] = p; else vblk[i - nb] = p;
    }
    return 1;
}

int engine_init(const Model *m, void *ewram, void *vram) {
    if (m->magic[0] != 'G' || m->magic[1] != 'L' || m->magic[2] != 'M' || m->magic[3] != '1') return 1;
    if (m->version != 1 || m->dim > MAX_DIM || m->hidden > MAX_HIDDEN || m->hidden < 2 * m->dim || m->head_dim > MAX_HEAD_DIM || m->vocab > MAX_VOCAB || m->layers * m->kv_heads > MAX_BLOCKS) return 2;
    eng.m = m;
    int ctx = m->seq > MAX_CTX ? MAX_CTX : m->seq;
    for (ctx &= ~7; ctx && !kv_place(ctx, ewram, vram); ctx -= 8) {}
    if (!ctx) return 3;
    eng.ctx = ctx;
    if (!eng.rng) eng.rng = 0x1234567;
    engine_reset();
    return 0;
}

static EWRAM_BSS u32 seen[MAX_VOCAB / 32]; // embedding rows already in context, for the repetition penalty
static void mark_seen(int tok) {
    u32 r = ((const u16 *)MODEL_PTR(eng.m, eng.m->off_tokrow))[tok];
    seen[r >> 5] |= 1u << (r & 31);
}
void engine_reset(void) {
    eng.pos = 0; eng.hash = 2166136261u;
    for (int i = 0; i < MAX_VOCAB / 32; i++) seen[i] = 0;
}

#define UNROLL _Pragma("clang loop unroll_count(4)")
// q[i] = round(t[i] * qmax / mx) where mx = max|t|; returns s with t[i] ~= q[i] * s
IWRAM_CODE static sf quantize_mx(const s32 *t, int n, int qmax, s32 *q, u32 mx) {
    if (!mx) { for (int i = 0; i < n; i++) q[i] = 0; return (sf){1u << 30, -200}; }
    int sh = clz32(mx) - 1;
    s32 r = qmax * recip16((mx << sh) >> 15) >> 8;
    UNROLL for (int i = 0; i < n; i++) q[i] = (mulhi(t[i] << sh, r) + 64) >> 7;
    return sf_mul(sf_recip(sf_norm(r, 0)), (sf){1u << 30, 9 - sh}); // 2^(39-sh) / r
}
IWRAM_CODE static sf quantize(const s32 *t, int n, int qmax, s32 *q) {
    u32 mx = 0;
    UNROLL for (int i = 0; i < n; i++) { s32 v = t[i]; u32 a = v < 0 ? -v : v; if (a > mx) mx = a; }
    return quantize_mx(t, n, qmax, q, mx);
}

// RMSNorm then quantize to qx. tmp must hold dim words.
IWRAM_CODE static sf norm_quant(const s32 *in, const Tensor *wt, s32 *tmp) {
    const s16 *w = MODEL_PTR(eng.m, wt->off);
    int n = eng.m->dim;
    u32 mx = 1;
    for (int i = 0; i < n; i++) { s32 v = in[i]; mx |= v < 0 ? -v : v; }
    int s = 17 - clz32(mx);
    u64 ss = 0;
    for (int i = 0; i < n; i++) {
        s32 v = s > 0 ? in[i] >> s : in[i] << -s;
        ss += (u64)((s64)v * v);
        tmp[i] = v * w[i];
    }
    sf scale = quantize(tmp, n, 127, qx);
    int e = 0;
    if (ss >> 32) { e = 32 - clz32((u32)(ss >> 32)); ss >>= e; }
    sf mean = sf_mul(sf_norm((u32)ss, e), sf_recip(sf_norm(n, 0)));
    scale.e += wt->exp;
    return sf_mul(scale, sf_recip(sf_sqrt(mean)));
}

// Attention scores in place: y = sum * step * 2^exp * xs, Q16. Returns the largest.
IWRAM_CODE static s32 scale_scores(s32 *y, const u16 *step, int n, int exp, sf xs) {
    s32 top = -0x7FFFFFFF - 1;
    s32 mm = xs.m >> 15;
    Sh sh = sh_of(-(exp + xs.e + 56));
    UNROLL for (int i = 0; i < n; i++) {
        s32 v = sh_do(mulhi(y[i] << 7, step[i] * mm), sh);
        y[i] = v; if (v > top) top = v;
    }
    return top;
}

static s32 sum_q(const s32 *q, int n) { s32 s = 0; for (int i = 0; i < n; i++) s += q[i]; return s; }

typedef struct { s32 corr; int groups; Sh sh; } MatCtx;
IWRAM_CODE static MatCtx mat_begin(const Tensor *t, int n, sf xs) {
    MatCtx c = {0, t->cols >> 5, sh_of(-(t->exp + xs.e + (t->bits == 8 ? 56 : 48)))};
    for (int i = n; i < t->cols; i++) qx[i] = 0;
    if (t->bits == 8) c.corr = 128 * sum_q(qx, t->cols);
    else for (int g = 0; g < c.groups; g++) corr4[g] = 8 * (u32)sum_q(qx + g * 32, 32) * 0x10001u;
    return c;
}
// Next `rows` rows of `t` times qx, Q16 (rows rounds up to a whole panel)
IWRAM_CODE static const u32 *mat_rows(const Tensor *t, const MatCtx *c, const u32 *w, int rows, sf xs, s32 *out) {
    s32 a[8];
    Sh sh = c->sh;
    int cols = t->cols;
    s32 *end = out + rows;
    if (t->bits == 8) {
        s32 mm = xs.m >> 15, corr = c->corr;
        while (out < end) {
            w = q8_panel(w, qx, cols, a, corr);
            u32 s01 = w[0], s23 = w[1]; w += 2;
            out[0] = sh_do(mulhi(a[0] << 7, (s32)(s16)s01 * mm), sh);
            out[1] = sh_do(mulhi(a[1] << 7, ((s32)s01 >> 16) * mm), sh);
            out[2] = sh_do(mulhi(a[2] << 7, (s32)(s16)s23 * mm), sh);
            out[3] = sh_do(mulhi(a[3] << 7, ((s32)s23 >> 16) * mm), sh);
            out += 4;
        }
        return w;
    }
    for (; out < end; out += 8) {
        w = q4_panel(w, qx, c->groups, corr4, a);
        for (int i = 0; i < 8; i++) out[i] = sh_do(mulhi(a[i], xs.m), sh);
    }
    return w;
}
IWRAM_CODE static void matvec(const Tensor *t, int n, sf xs, s32 *out) {
    MatCtx c = mat_begin(t, n, xs);
    mat_rows(t, &c, MODEL_PTR(eng.m, t->off), t->rows, xs, out);
}

IWRAM_CODE static void rope(s32 *v, int heads, int pos) {
    int hd = eng.m->head_dim;
    const s16 *tab = (const s16 *)MODEL_PTR(eng.m, eng.m->off_rope) + pos * hd;
    for (int i = 0; i < hd; i += 2) {
        s32 c = tab[i], s = tab[i + 1];
        for (s32 *p = v + i, *e = v + heads * hd; p < e; p += hd) {
            s32 a = p[0], b = p[1];
            p[0] = (s32)(((s64)a * c - (s64)b * s) >> 14);
            p[1] = (s32)(((s64)a * s + (s64)b * c) >> 14);
        }
    }
}

static u16 step_of(sf s, int exp) { // scale of a Q16 vector -> u15 step in 2^exp units
    int sh = exp + 16 - s.e;
    u32 v = sh > 31 ? 0 : sh > 0 ? s.m >> sh : 32767;
    return v > 32767 ? 32767 : v;
}
// Word-wide read-modify-write: VRAM has no byte writes
IWRAM_CODE static void kv_put(int b, int slot, const s32 *k, u16 ks, const s32 *v, u16 vs) {
    const Model *m = eng.m;
    int hd = m->head_dim, ctx = eng.ctx;
    int four = m->kvbits == 4, lg = four ? 3 : 2, w = four ? 4 : 8;
    u32 mask = (1u << w) - 1;
    kstep[b * ctx + slot] = ks; vstep[b * ctx + slot] = vs;
    int lane = slot & ((1 << lg) - 1);
    u32 *p = kblk[b] + (slot >> lg) * hd;
    u32 bias = four ? 8 : lane & 1 ? 0 : 128;
    for (int d = 0; d < hd; d++) p[d] = (p[d] & ~(mask << lane * w)) | (((k[d] + bias) & mask) << lane * w);
    p = vblk[b] + slot;
    for (int d = 0; d < hd; p += ctx) {
        u32 word = 0;
        for (int i = 0; i < 1 << lg; i++, d++) word |= ((v[d] + (four ? 8 : i & 1 ? 0 : 128)) & mask) << i * w;
        *p = word;
    }
}

#ifndef GBA
void (*engine_kv_hook)(const s32 *, u16, const s32 *, u16);
#endif
static void kv_store(int b, int slot, const s32 *k, const s32 *v) {
    const Model *m = eng.m;
    s32 qk[MAX_HEAD_DIM], qv[MAX_HEAD_DIM];
    int hd = m->head_dim, qm = m->kvbits == 4 ? 7 : 127;
    u16 ks = step_of(quantize(k, hd, qm, qk), m->kexp), vs = step_of(quantize(v, hd, qm, qv), m->vexp);
#ifndef GBA
    if (engine_kv_hook) engine_kv_hook(qk, ks, qv, vs);
#endif
    kv_put(b, slot, qk, ks, qv, vs);
}
void engine_load_prefix(void) {
    const Model *m = eng.m;
    engine_reset();
    if (!m->off_prefix_kv) return;
    const u16 *t = MODEL_PTR(m, m->off_prefix_tok);
    const u8 *p = MODEL_PTR(m, m->off_prefix_kv);
    int hd = m->head_dim;
    for (int s = 0; s < m->n_prefix; s++) {
        mark_seen(t[s]);
        for (int b = 0; b < m->layers * m->kv_heads; b++, p += 4 + 2 * hd) {
            const PrefixKV *e = (const PrefixKV *)p;
            s32 k[MAX_HEAD_DIM], v[MAX_HEAD_DIM];
            for (int d = 0; d < hd; d++) { k[d] = e->kv[d]; v[d] = e->kv[hd + d]; }
            kv_put(b, s, k, e->kstep, v, e->vstep);
        }
    }
    eng.pos = m->n_prefix; eng.hash = m->prefix_hash;
}

// Rows `rows` of a KV matrix (panels `stride` words apart, `cols` columns) times qx -> raw sums
IWRAM_CODE static void kv_mat(const u32 *p, int stride, int rows, int cols, s32 *sum) {
    if (eng.m->kvbits == 8) {
        s32 c = 128 * sum_q(qx, cols);
        for (int r = 0; r < rows; r += 4, p += stride) q8_panel(p, qx, cols, sum + r, c);
        return;
    }
    int groups = (cols + 31) >> 5;
    for (int g = 0; g < groups; g++) {
        int n = cols - g * 32; if (n > 32) n = 32;
        corr4[g] = 8 * (u32)sum_q(qx + g * 32, n) * 0x10001u;
    }
    for (int r = 0; r < rows; r += 8, p += stride) {
        for (int i = 0; i < 8; i++) sum[r + i] = 0;
        for (int g = 0; g < groups; g++) {
            int n = cols - g * 32; if (n > 32) n = 32;
            q4_raw(p + g * 32, qx + g * 32, n, corr4[g], sum + r);
        }
    }
}

IWRAM_CODE static void attend(int b, const s32 *q, int n, sf inv_sqrt_hd, s32 *out) {
    const Model *m = eng.m;
    int hd = m->head_dim, ctx = eng.ctx;
    sf qs = quantize(q, hd, 127, qx);
    qs.e -= 16;
    kv_mat(kblk[b], hd, n, hd, sc);
    s32 mx = scale_scores(sc, kstep + b * ctx, n, m->kexp, sf_mul(qs, inv_sqrt_hd));
    const u16 *vs = vstep + b * ctx;
    u32 total = 0, big = 0;
    UNROLL for (int i = 0; i < n; i++) {
        u32 d = (u32)(mx - sc[i]) >> 9, e = 0;
        if (d < 1536) { e = exp_tab[d]; total += e; e *= vs[i]; if (e > big) big = e; }
        sc[i] = e;
    }
    sf as = quantize_mx(sc, n, 127, qx, big);
    int pad = (n + 3) & ~3;
    for (int i = n; i < pad; i++) qx[i] = 0;
    kv_mat(vblk[b], ctx, hd, pad, out);
    as = sf_mul(as, sf_recip(sf_norm(total, 0)));
    s32 mm = as.m;
    Sh sh = sh_of(-(m->vexp + as.e + 41)); // (sum<<7) * m >> 32, to Q16
    for (int i = 0; i < hd; i++) out[i] = sh_do(mulhi(out[i] << 7, mm), sh);
}

static void embed(int tok) {
    const Model *m = eng.m;
    const Tensor *t = &m->emb;
    const u32 *w = MODEL_PTR(m, t->off);
    tok = ((const u16 *)MODEL_PTR(m, m->off_tokrow))[tok]; // token id -> embedding row
    int sh = -(t->exp + 16);
    if (t->bits == 8) {
        w += (tok >> 2) * (t->cols + 2);
        int r = tok & 3; s32 s = ((const s16 *)(w + t->cols))[r];
        for (int i = 0; i < m->dim; i++) {
            u32 b = w[i] >> 8 * r & 255;
            x[i] = shr((r & 1 ? (s32)(s8)b : (s32)b - 128) * s, sh);
        }
    } else {
        int r = tok & 7;
        w += (tok >> 3) * (t->cols / 32) * 36;
        for (int i = 0; i < m->dim; i++) {
            const u32 *g = w + (i >> 5) * 36;
            s32 s = ((const s16 *)(g + 32))[(r & 3) * 2 + (r >> 2)];
            x[i] = shr(((s32)(g[i & 31] >> 4 * r & 15) - 8) * s, sh);
        }
    }
}

IWRAM_CODE static void swiglu(s32 *h, const s32 *gate, int n) {
    for (int i = 0; i < n; i++) {
        s32 a = h[i], ix = (a >> 9) + 1024;
        s32 g = ix < 0 ? 0 : ix > 2047 ? 65535 : sig_tab[ix];
        s32 silu = (s32)((s64)a * g >> 16);
        h[i] = (s32)((s64)silu * gate[i] >> 16);
    }
}
// hb = silu(w1 x) * (w3 x), with w3 done in strips so only one hidden-size buffer is needed
IWRAM_CODE static void ffn_hidden(const Layer *L, sf s) {
    matvec(&L->w1, eng.m->dim, s, hb);
    MatCtx c = mat_begin(&L->w3, eng.m->dim, s);
    const u32 *w = MODEL_PTR(eng.m, L->w3.off);
    s32 y[32];
    for (int r = 0, n; r < L->w3.rows; r += n) {
        n = L->w3.rows - r; if (n > 32) n = 32;
        w = mat_rows(&L->w3, &c, w, n, s, y);
        swiglu(hb + r, y, n);
    }
}
IWRAM_CODE static void add_to_x(const s32 *a) { for (int i = 0; i < eng.m->dim; i++) x[i] += a[i]; }

static sf out_scale; // qx holds the final hidden state between forward and sample

void engine_forward(int tok) {
    const Model *m = eng.m;
    const Layer *L = MODEL_PTR(m, m->off_layers);
    int hd = m->head_dim, rep = m->heads / m->kv_heads;
    int slot = eng.pos < eng.ctx ? eng.pos : m->pin + (eng.pos - m->pin) % (eng.ctx - m->pin);
    s32 *qv = hb, *kvb = hb + m->dim;
    int n = eng.pos + 1 < eng.ctx ? eng.pos + 1 : eng.ctx;
    sf isq = sf_recip(sf_sqrt(sf_norm(hd, 0)));
    embed(tok);
    mark_seen(tok);
    for (int l = 0; l < m->layers; l++, L++) {
        if (engine_progress) engine_progress(l * 2, m->layers * 2);
        u32 t0 = cycles_now(), t1;
        sf s = norm_quant(x, &L->rms_att, hb);
        matvec(&L->wq, m->dim, s, qv);
        matvec(&L->wk, m->dim, s, kvb);
        matvec(&L->wv, m->dim, s, xa);
        t1 = cycles_now(); eng.prof[PROF_ATT] += t1 - t0; t0 = t1;
        rope(qv, m->heads, eng.pos);
        rope(kvb, m->kv_heads, eng.pos);
        for (int h = 0; h < m->kv_heads; h++) kv_store(l * m->kv_heads + h, slot, kvb + h * hd, xa + h * hd);
        for (int k = 0, h = 0; k < m->kv_heads; k++)
            for (int r = 0; r < rep; r++, h++) attend(l * m->kv_heads + k, qv + h * hd, n, isq, xa + h * hd);
        t1 = cycles_now(); eng.prof[PROF_KV] += t1 - t0; t0 = t1;
        s = quantize(xa, m->dim, 127, qx);
        s.e -= 16;
        matvec(&L->wo, m->dim, s, xa);
        add_to_x(xa);
        t1 = cycles_now(); eng.prof[PROF_ATT] += t1 - t0; t0 = t1;
        if (engine_progress) engine_progress(l * 2 + 1, m->layers * 2);
        s = norm_quant(x, &L->rms_ffn, hb);
        ffn_hidden(L, s);
        s = quantize(hb, m->hidden, 127, qx);
        s.e -= 16;
        matvec(&L->w2, m->hidden, s, xa);
        add_to_x(xa);
        eng.prof[PROF_FFN] += cycles_now() - t0;
    }
    out_scale = norm_quant(x, &m->rms_final, hb);
    for (int i = 0; i < m->dim; i++) eng.hash = (eng.hash ^ (u8)qx[i]) * 16777619u;
    eng.hash = (eng.hash ^ out_scale.m) * 16777619u;
    eng.pos++;
}

#ifndef GBA
void engine_logits(s32 *out) {
    const Tensor *t = &eng.m->emb;
    MatCtx c = mat_begin(t, eng.m->dim, out_scale);
    static s32 y[65536];
    const u16 *rowtok = MODEL_PTR(eng.m, eng.m->off_rowtok);
    mat_rows(t, &c, MODEL_PTR(eng.m, t->off), t->rows, out_scale, y);
    for (u32 r = 0; r < eng.m->vocab; r++) out[rowtok[r]] = r < eng.m->head_rows ? y[r] : -100 * 65536;
}
#endif

static void penalize(s32 *y, u32 bits) { // y / p when positive, y * p when negative
    s32 p = eng.m->rep_q16, inv = (s32)(0xFFFFFFFFu / (u32)p);
    for (int i = 0; bits; i++, bits >>= 1) if (bits & 1) y[i] = (s32)((s64)y[i] * (y[i] > 0 ? inv : p) >> 16);
}

// Logits are never stored: a 32000-entry array would not fit beside the KV cache.
IWRAM_CODE static int top_logits(int k, u16 *ids, s32 *val) {
    const Tensor *t = &eng.m->emb;
    MatCtx c = mat_begin(t, eng.m->dim, out_scale);
    const u32 *w = MODEL_PTR(eng.m, t->off);
    s32 y[32], lo = -0x7FFFFFFF - 1;
    int cnt = 0, at = 0;
    for (int r = 0, rows = eng.m->head_rows; r < rows;) {
        if (engine_progress && !(r & 511)) engine_progress(r, -rows);
        w = mat_rows(t, &c, w, 32, out_scale, y); // head_rows is a multiple of 32
        u32 sb = seen[r >> 5];
        if (sb && eng.m->rep_q16) penalize(y, sb);
        for (int i = 0; i < 32; i++) {
            if (y[i] <= lo && cnt == k) continue;
            if (cnt < k) at = cnt++;
            ids[at] = r + i; val[at] = y[i];
            if (cnt < k) continue;
            lo = val[at = 0];
            for (int j = 1; j < k; j++) if (val[j] < lo) lo = val[at = j];
        }
        r += 32;
    }
    return cnt;
}

int engine_sample(int temp_q8) {
    u16 ids[TOPK]; s32 val[TOPK];
    u32 t0 = cycles_now();
    int n = top_logits(temp_q8 ? TOPK : 1, ids, val), pick = 0;
    if (temp_q8) {
        s32 mx = val[0];
        for (int i = 1; i < n; i++) if (val[i] > mx) mx = val[i];
        u32 p[TOPK], total = 0, inv = 65536u / (u32)temp_q8; // Q8 of 1/T
        for (int i = 0; i < n; i++) {
            u32 d = (u32)((u64)(u32)(mx - val[i]) * inv >> 17);
            total += p[i] = d < 1536 ? exp_tab[d] : 0;
        }
        u32 r = eng.rng; r ^= r << 13; r ^= r >> 17; r ^= r << 5; eng.rng = r;
        u32 at = (u32)((u64)r * total >> 32);
        while (pick < n - 1 && at >= p[pick]) at -= p[pick++];
    }
    eng.prof[PROF_OUT] += cycles_now() - t0;
    return ((const u16 *)MODEL_PTR(eng.m, eng.m->off_rowtok))[ids[pick]];
}
