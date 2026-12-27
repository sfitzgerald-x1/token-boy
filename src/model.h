// model.bin layout, written by tools/convert.py. All little-endian, offsets from file start.
#pragma once
#include <stdint.h>
typedef uint8_t u8; typedef int8_t s8; typedef uint16_t u16; typedef int16_t s16;
typedef uint32_t u32; typedef int32_t s32; typedef uint64_t u64; typedef int64_t s64;

// bits 8:  4-row panels: `cols` words, byte r = row r (rows 0,2 biased +128), then 4 s16 row scales
// bits 4:  8-row panels of 32-column groups: 32 words, nibble r = row r + 8, then s16 scales 0,4,1,5,2,6,3,7
// bits 16: s16 vector.  Real value = integer * scale * 2^exp
typedef struct { u32 off; u16 rows, cols; s16 exp; u16 bits; } Tensor;
typedef struct { Tensor rms_att, wq, wk, wv, wo, rms_ffn, w1, w2, w3; } Layer;
typedef struct {
    char magic[4]; u32 version, size; char name[20];
    u16 dim, hidden, layers, heads, kv_heads, head_dim, vocab, seq, wbits, kvbits, rope_pos, max_tok_len;
    s16 kexp, vexp;
    u32 off_layers, off_rope, off_tokofs, off_tokstr, off_tokrank, off_toksort;
    Tensor emb, rms_final;
    u32 head_rows, off_rowtok, off_tokrow; // embedding rows are sorted by how often the token is predicted;
                                           // only the first head_rows are scored as output candidates
    u16 style;             // STYLE_STORY: SentencePiece BPE, continues text.  STYLE_QA: GPT-2 BPE, one question per context
    u16 pin;               // context slots never overwritten once the KV ring wraps
    u16 n_prefix, n_suffix; // fixed prompt text around the user's question
    u32 rep_q16;           // repetition penalty applied to tokens already in context, Q16; 0 = off
    u32 off_prefix_tok, off_prefix_kv, off_suffix, off_tokleft; // tokleft: left half of each token's BPE merge
    u32 prefix_hash;
} Model;
enum { STYLE_STORY, STYLE_QA };
// prefix KV: for each token, for each layer * kv_head
typedef struct { u16 kstep, vstep; s8 kv[]; } PrefixKV; // head_dim keys then head_dim values
#define MODEL_PTR(m, off) ((const void *)((const u8 *)(m) + (off)))

#define MAX_DIM 512      // these set the IWRAM buffers in engine.c; hidden must be at least 2 * dim
#define MAX_HIDDEN 1408
#define MAX_HEAD_DIM 64
#define MAX_VOCAB 32768
#define MAX_CTX 512
