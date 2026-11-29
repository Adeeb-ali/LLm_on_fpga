// TinyChat-Z2 v2: tinychat_core -- the whole SmolLM2-135M token step on the FPGA.
// Bit-exact with software_work/golden (docs/fixed_point_spec.md).
#pragma once
#include <ap_int.h>
#include <stdint.h>

typedef ap_uint<64> word_t;    // one AXI beat
typedef ap_uint<128> xword_t;  // 16 INT8 activation codes

#define NP 4                   // weight ports (HP0..HP3), each streams 1/NP of the rows of every matrix
#define D 576
#define NL 30
#define NH 9
#define NKV 3
#define HD 64
#define FF 1536
#define VOCAB 49152
#define MAXCTX 1024
#define MAX_COLS 1536
#define MAX_G (MAX_COLS / 32)

// KV cache layout in DDR (64-bit words), base = kv pointer
//   K codes  [l][j][s][8 words]      V codes same layout after K
//   K scales [l][s] 1 word: byte 2j = m, byte 2j+1 = e (signed) for kv head j;  V scales same after K scales
#define KV_ROW_WORDS 8
#define KV_K_OFF 0
#define KV_V_OFF (NL * NKV * MAXCTX * KV_ROW_WORDS)
#define KV_SK_OFF (2 * KV_V_OFF)
#define KV_SV_OFF (KV_SK_OFF + NL * MAXCTX)
#define KV_WORDS (KV_SV_OFF + NL * MAXCTX)

// One call = one token at position pos:
//   w0..w3 : the DDR weight image (all four point at the same image; one AXI port each)
//   kv     : KV cache (KV_WORDS words), out : top-40 result, 40 words = (id | value << 32)
//   emb_word / norm_word : word offsets of the embedding table and the norm weights in the image
// Returns 0, or 1 if pos >= MAXCTX.
int tinychat_core(const word_t *w0, const word_t *w1, const word_t *w2, const word_t *w3, word_t *kv, word_t *out,
                  unsigned token, unsigned pos, unsigned emb_word, unsigned norm_word);
