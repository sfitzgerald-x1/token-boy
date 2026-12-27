// SentencePiece-style greedy BPE, matching llama2.c's run.c
#include "engine.h"
static const u8 *tok_str(const Model *m, int t, int *len) {
    const u32 *o = MODEL_PTR(m, m->off_tokofs);
    *len = o[t + 1] - o[t];
    return (const u8 *)MODEL_PTR(m, m->off_tokstr) + o[t];
}
static int find2(const Model *m, const u8 *a, int la, const u8 *b, int lb) { // token equal to a+b, or -1
    const u16 *srt = MODEL_PTR(m, m->off_toksort);
    int lo = 0, hi = m->vocab, n = la + lb;
    while (lo < hi) { // lower bound, so the lowest id wins among duplicates
        int mid = (lo + hi) >> 1, l, c = 0;
        const u8 *s = tok_str(m, srt[mid], &l);
        for (int i = 0; !c && i < n; i++) c = i >= l ? -1 : (int)s[i] - (i < la ? a[i] : b[i - la]);
        if (c < 0) lo = mid + 1; else hi = mid;
    }
    if (lo == m->vocab) return -1;
    int l; const u8 *s = tok_str(m, srt[lo], &l);
    if (l != n) return -1;
    for (int i = 0; i < n; i++) if (s[i] != (i < la ? a[i] : b[i - la])) return -1;
    return srt[lo];
}
// Repeatedly merge the best-ranked adjacent pair in out[first..n); returns the new n
static int merge(const Model *m, u16 *out, int first, int n) {
    const u16 *rank = MODEL_PTR(m, m->off_tokrank), *left = m->off_tokleft ? MODEL_PTR(m, m->off_tokleft) : 0;
    for (;;) {
        int best = -1, at = 0, id = 0;
        for (int i = first; i + 1 < n; i++) {
            int la, lb;
            const u8 *a = tok_str(m, out[i], &la), *b = tok_str(m, out[i + 1], &lb);
            if (la + lb > m->max_tok_len) continue;
            int t = find2(m, a, la, b, lb);
            if (t >= 0 && rank[t] > best && (!left || left[t] == out[i])) { best = rank[t]; at = i; id = t; }
        }
        if (best < 0) return n;
        out[at] = id;
        for (int i = at + 1; i + 1 < n; i++) out[i] = out[i + 1];
        n--;
    }
}
static int cls(u8 c) { // 0 space, 1 letter, 2 digit, 3 other
    return c == ' ' || (c >= 9 && c <= 13) ? 0 : (c | 32) >= 'a' && (c | 32) <= 'z' ? 1 : c >= '0' && c <= '9' ? 2 : 3;
}
static int word_len(const u8 *p) { // GPT-2 pre-tokenizer, ASCII only (all the on-screen keyboard can type)
    static const char con[7][3] = {"s", "t", "re", "ve", "m", "ll", "d"};
    if (*p == '\'') for (int i = 0; i < 7; i++) {
        int l = con[i][1] ? 2 : 1;
        if (p[1] == con[i][0] && (l == 1 || p[2] == con[i][1])) return l + 1;
    }
    int n = *p == ' ' && p[1] && cls(p[1]), k = p[n] ? cls(p[n]) : 0;
    if (k) { while (p[n] && cls(p[n]) == k) n++; return n; }
    for (n = 0; p[n] && !cls(p[n]);) n++;
    return p[n] && n > 1 ? n - 1 : n; // leave one space for the next word
}
static int encode_gpt2(const Model *m, const char *text, u16 *out, int max) {
    int n = 0;
    for (const u8 *p = (const u8 *)text; *p;) {
        int l = word_len(p), first = n;
        for (int i = 0; i < l && n < max; i++) { int t = find2(m, p + i, 1, 0, 0); if (t >= 0) out[n++] = t; }
        n = merge(m, out, first, n);
        p += l;
    }
    return n;
}
int tok_encode(const Model *m, const char *text, int bos, u16 *out, int max) {
    if (m->style == STYLE_QA) return encode_gpt2(m, text, out, max);
    int n = 0;
    if (bos) out[n++] = 1;
    int first = n;
    if (*text) { int t = find2(m, (const u8 *)" ", 1, 0, 0); if (t >= 0) out[n++] = t; }
    for (const u8 *p = (const u8 *)text; *p && n < max;) {
        int l = 1;
        while ((p[l] & 0xC0) == 0x80) l++;
        int t = find2(m, p, l, 0, 0);
        if (t >= 0) out[n++] = t;
        else for (int i = 0; i < l && n < max; i++) out[n++] = p[i] + 3;
        p += l;
    }
    return merge(m, out, first, n);
}
int tok_prompt(const Model *m, const char *text, int fresh, u16 *out, int max) {
    if (m->style != STYLE_QA) return tok_encode(m, text, fresh, out, max);
    int n = tok_encode(m, text, 0, out, max - m->n_suffix);
    const u16 *s = MODEL_PTR(m, m->off_suffix);
    for (int i = 0; i < m->n_suffix; i++) out[n++] = s[i];
    return n;
}
int tok_is_stop(const Model *m, int t) { return t == 1 || t == 2 || (m->style == STYLE_QA && t == 0); }
static int hex(u8 c) { return c <= '9' ? c - '0' : (c | 32) - 'a' + 10; }
int tok_decode(const Model *m, int prev, int tok, char *out) {
    int l, n = 0; const u8 *s = tok_str(m, tok, &l);
    if (m->style == STYLE_QA) { for (; n < l; n++) out[n] = s[n]; out[n] = 0; return n; }
    if (prev == 1 && l && s[0] == ' ') { s++; l--; }
    if (l == 6 && s[0] == '<' && s[1] == '0' && s[2] == 'x') out[n++] = hex(s[3]) << 4 | hex(s[4]);
    else for (; n < l; n++) out[n] = s[n];
    out[n] = 0;
    return n;
}
