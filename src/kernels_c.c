// Host versions of the kernels in kernels.s. Same integer results.
#include "engine.h"
const u32 *q8_panel(const u32 *w, const s32 *x, int n, s32 out[4], s32 corr) {
    s32 a[4] = {0};
    for (int c = 0; c < n; c++) {
        u32 v = w[c];
        a[0] += (s32)(u8)v * x[c];         a[1] += (s32)(s8)(v >> 8) * x[c];
        a[2] += (s32)(u8)(v >> 16) * x[c]; a[3] += (s32)(s8)(v >> 24) * x[c];
    }
    out[0] = a[0] - corr; out[1] = a[1]; out[2] = a[2] - corr; out[3] = a[3];
    return w + n;
}
static void q4_sum(const u32 *w, const s32 *x, int n, s32 a[8]) {
    for (int r = 0; r < 8; r++) {
        a[r] = 0;
        for (int c = 0; c < n; c++) a[r] += (s32)((w[c] >> (4 * r) & 15) - 8) * x[c];
    }
}
void q4_raw(const u32 *w, const s32 *x, int n, u32 corr, s32 acc[8]) {
    s32 a[8]; (void)corr;
    q4_sum(w, x, n, a);
    for (int r = 0; r < 8; r++) acc[r] += a[r];
}
const u32 *q4_panel(const u32 *w, const s32 *x, int groups, const u32 *corr, s32 acc[8]) {
    (void)corr;
    for (int r = 0; r < 8; r++) acc[r] = 0;
    for (int g = 0; g < groups; g++, x += 32, w += 36) {
        s32 a[8]; const s16 *sc = (const s16 *)(w + 32);
        q4_sum(w, x, 32, a);
        for (int r = 0; r < 8; r++) acc[r] += a[r] * sc[(r & 3) * 2 + (r >> 2)];
    }
    return w;
}
