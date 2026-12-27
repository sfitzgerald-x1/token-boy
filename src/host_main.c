// Host driver.  gen <model> <prompt> <n> <temp_q8> : text to stdout, stats to stderr
//               a 7th argument keeps going past end-of-story, like Report.want
//               eval <model> < token ids            : float32 logits per position to stdout; -1 resets
//               tok <model> <text>
//               prefix <model>                      : precomputed prompt KV, used by convert.py
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "engine.h"
static u32 ew[KV_EWRAM_BYTES / 4], vr[KV_VRAM_BYTES / 4];
static int hd;
static void emit_kv(const s32 *k, u16 ks, const s32 *v, u16 vs) {
    fwrite(&ks, 2, 1, stdout); fwrite(&vs, 2, 1, stdout);
    for (int i = 0; i < hd; i++) putchar(k[i]);
    for (int i = 0; i < hd; i++) putchar(v[i]);
}
int main(int ac, char **av) {
    FILE *f = ac > 2 ? fopen(av[2], "rb") : 0;
    if (!f) return fprintf(stderr, "usage: host gen|eval|tok model.bin ...\n"), 2;
    fseek(f, 0, SEEK_END); long n = ftell(f); rewind(f);
    void *b = malloc(n); if (fread(b, 1, n, f) != (size_t)n) return 1;
    const Model *m = b;
    int rc = engine_init(m, ew, vr);
    if (rc) return fprintf(stderr, "engine_init %d\n", rc), 1;
    if (!strcmp(av[1], "tok")) {
        u16 t[512]; int k = tok_prompt(m, av[3], 1, t, 512);
        for (int i = 0; i < k; i++) printf("%d ", t[i]);
        puts(""); return 0;
    }
    if (!strcmp(av[1], "eval")) {
        s32 *lg = malloc((m->vocab + 8) * 4); float *o = malloc(m->vocab * 4); int t;
        while (scanf("%d", &t) == 1) {
            if (t < 0) { engine_reset(); continue; }
            engine_forward(t); engine_logits(lg);
            for (int i = 0; i < m->vocab; i++) o[i] = lg[i] / 65536.f;
            fwrite(o, 4, m->vocab, stdout); fflush(stdout);
        }
        fprintf(stderr, "ctx %d\n", eng.ctx); return 0;
    }
    if (!strcmp(av[1], "prefix")) { // run the prefix tokens, emit their quantized KV, then the state hash
        engine_kv_hook = emit_kv; hd = m->head_dim;
        const u16 *p = MODEL_PTR(m, m->off_prefix_tok);
        for (int i = 0; i < m->n_prefix; i++) engine_forward(p[i]);
        fwrite(&eng.hash, 4, 1, stdout); return 0;
    }
    u16 t[512]; int k = tok_prompt(m, av[3], 1, t, 512), max = atoi(av[4]), T = atoi(av[5]), prev = m->style == STYLE_QA ? -1 : t[0];
    engine_load_prefix();
    for (int i = 0; i < k; i++) { engine_forward(t[i]); if (i && m->style == STYLE_STORY) { char s[256]; tok_decode(m, prev, t[i], s); fputs(s, stdout); prev = t[i]; } }
    int g = 0;
    for (; g < max; g++) {
        int nx = engine_sample(T); if (tok_is_stop(m, nx) && ac < 7) break;
        char s[256]; tok_decode(m, prev, nx, s); fputs(s, stdout); prev = nx;
        engine_forward(nx);
    }
    puts("");
    fprintf(stderr, "ctx %d  prompt %d  generated %d  hash %08x\n", eng.ctx, k, g, eng.hash);
}
