#pragma once
#include "model.h"
#ifdef GBA
#define IWRAM_CODE __attribute__((section(".iwram.text"), noinline))
#define EWRAM_BSS __attribute__((section(".ewram.bss")))
u32 cycles_now(void);
#else
#define IWRAM_CODE
#define EWRAM_BSS
static inline u32 cycles_now(void) { return 0; }
#endif

// KV cache lives in two regions: EWRAM, then the VRAM the tile UI does not use.
#ifndef KV_EWRAM_BYTES
#define KV_EWRAM_BYTES (236 * 1024)
#endif
#define KV_VRAM_BYTES (80 * 1024)

#define TOPK 32
enum { PROF_ATT, PROF_KV, PROF_FFN, PROF_OUT, PROF_N };
typedef struct {
    const Model *m;
    int ctx;        // context slots that fit in memory; older tokens are overwritten after that
    int pos;        // tokens consumed since reset
    u32 hash;       // FNV-1a over every final hidden state since reset, for host/GBA comparison
    u32 rng;
    u32 prof[PROF_N];
} Engine;
extern Engine eng;

int engine_init(const Model *m, void *ewram, void *vram); // 0 ok
void engine_reset(void);
void engine_load_prefix(void);             // reset, then restore the precomputed prompt prefix
void engine_forward(int tok);              // consume a token
int engine_sample(int temp_q8);            // next token from the last hidden state; 0 = greedy
extern void (*engine_progress)(int step, int total);
#ifndef GBA
void engine_logits(s32 *out);              // Q16, host testing only
extern void (*engine_kv_hook)(const s32 *k, u16 kstep, const s32 *v, u16 vstep);
#endif

int tok_encode(const Model *m, const char *text, int bos, u16 *out, int max);
int tok_prompt(const Model *m, const char *text, int fresh, u16 *out, int max); // text plus any suffix
int tok_is_stop(const Model *m, int tok);
int tok_decode(const Model *m, int prev, int tok, char *out); // returns length, NUL-terminates

// kernels: x holds one s8-range value per s32 word
const u32 *q8_panel(const u32 *w, const s32 *x, int ncols, s32 out[4], s32 corr);
const u32 *q4_panel(const u32 *w, const s32 *x, int groups, const u32 *corr, s32 acc[8]);
void q4_raw(const u32 *w, const s32 *x, int ncols, u32 corr, s32 acc[8]);
