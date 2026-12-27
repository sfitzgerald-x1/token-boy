// Fixed at 0x02000000 so a debugger or tools/harness.c can read results without symbols.
#pragma once
#include "model.h"
enum { ST_BOOT, ST_IDLE, ST_PREFILL, ST_GEN, ST_BENCH, ST_BENCH_DONE, ST_ERROR = 99 };
typedef struct {
    u32 magic, state, ntok, hash, ctx, cycles, prefill_kcycles /* cycles / 1024 */, prefill_tok, prof[4];
    u32 turn;               // replies finished
    u32 tok_cycles[640];    // cycles for each generated token (UI included in chat)
    u16 tok[640];
    u32 kcycles;            // benchmark cycles / 1024, safe for runs longer than 256 s
    u32 online, rx_bytes;   // link mode
    u32 pics;               // pictures received
    u32 want;               // poke before starting the benchmark: tokens to run, ignoring end-of-story
} Report;
