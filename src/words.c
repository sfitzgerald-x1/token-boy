#include "words.h"
static int low(int c) { return c >= 'A' && c <= 'Z' ? c + 32 : c; }
static int in_word(int c) { c = low(c); return (c >= 'a' && c <= 'z') || c == '\''; }
static int starts(const char *w, const char *p, int n) { for (int i = 0; i < n; i++) if (low(w[i]) != low(p[i])) return 0; return 1; }
static int same(const char *a, const char *b) { for (; *a && low(*a) == low(*b); a++) b++; return !*a && !*b; }
static int find(const char *w, int n) {
    int c = low(w[0]) - 'a';
    if (c < 0 || c > 25) return -1;
    for (int i = word_letter[c]; i < word_letter[c + 1]; i++) { const char *t = word_text + word_off[i]; if (starts(t, w, n) && !t[n]) return i; }
    return -1;
}
int word_common(const char *w) {
    int c = low(w[0]) - 'a';
    if (c < 0 || c > 25) return 1;
    for (int i = word_letter[c]; i < word_letter[c + 1] && i < word_letter[c] + 60; i++) if (same(word_text + word_off[i], w)) return 1;
    return 0;
}
static int add(char out[NSUG][SUG_LEN], int k, const char *w, const char *p, int n) {
    if (k == NSUG || !starts(w, p, n) || !w[n]) return k;
    for (int i = 0; i < k; i++) if (same(out[i], w)) return k;
    int i = 0; for (; w[i] && i < SUG_LEN - 1; i++) out[k][i] = i < n ? p[i] : w[i]; // keep the capitals already typed
    out[k][i] = 0;
    return k + 1;
}
int suggest(const char *in, int len, char (*recent)[SUG_LEN], int nrecent, char out[NSUG][SUG_LEN], int *typed) {
    int a = len; while (a && in_word(in[a - 1])) a--;
    const char *p = in + a; int n = len - a, k = 0;
    *typed = n;
    if (n >= SUG_LEN - 1 || (!n && len && in[len - 1] != ' ')) return 0;
    int e = a; while (e && in[e - 1] == ' ') e--;
    int s = e; while (s && in_word(in[s - 1])) s--;
    int nw = word_letter[26], prev = s < e ? find(in + s, e - s) : !e || in[e - 1] == '.' || in[e - 1] == '?' || in[e - 1] == '!' ? nw : -1;
    int lo = prev < 0 ? 0 : next_start[prev], hi = prev < 0 ? 0 : next_start[prev + 1];
    if (n) { // a likely follower first, then something the conversation mentioned, then the commonest
        for (int i = lo; i < hi && k < NSUG - 1; i++) k = add(out, k, word_text + word_off[next_id[i]], p, n);
        if (n > 1) for (int i = 0, k0 = k; i < nrecent && k == k0; i++) k = add(out, k, recent[i], p, n);
    }
    for (int i = lo; i < hi && k < NSUG; i++) k = add(out, k, word_text + word_off[next_id[i]], p, n);
    int c = n ? low(p[0]) - 'a' : -1;
    if (c >= 0 && c < 26) for (int i = word_letter[c]; i < word_letter[c + 1] && k < NSUG; i++) k = add(out, k, word_text + word_off[i], p, n);
    return k;
}
