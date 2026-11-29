/* TinyChat-Z2 golden model in C: bit-exact copy of golden/fixedpoint.py (see docs/fixed_point_spec.md).
 *
 * Reads the DDR weight image written by golden/weight_writer.py and runs SmolLM2-135M token by token
 * with an INT8 KV cache, using only integer arithmetic.
 *
 *   golden <weights.bin> <ids.bin> <out.bin> [full|top40]
 *     ids.bin : int32 token ids, fed one by one (prompt + continuation)
 *     out.bin : full  -> int32 logits [T][49152] (V format, 14 fraction bits)
 *               top40 -> per token 40 x (int32 id, int32 logit)
 *   golden <weights.bin> --bench N     time N decode steps (prints ms/token)
 *
 * Build: gcc -O3 -march=native -o golden golden.c   (also builds for the Cortex-A9: arm-linux-gnueabihf-gcc -O3)
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "tables.h"

#define D 576
#define NL 30
#define NH 9
#define NKV 3
#define HD 64
#define FF 1536
#define VOCAB 49152
#define NMAT 211
#define MAXCTX 2048
#define VMAX 2147483647LL
#define VMIN (-2147483648LL)

typedef struct {
    uint32_t bits, rows, cols, groups, row_bytes, scale_bytes;
    const uint8_t *data; /* first row */
} Mat;

static Mat mats[NMAT];
static const uint8_t *emb;     /* [VOCAB][584] */
static const int32_t *norms;   /* [61][576] */

/* KV cache: codes + scale (m, e) per head vector */
static int8_t kc[NL][MAXCTX][NKV][HD], vc[NL][MAXCTX][NKV][HD];
static int16_t km[NL][MAXCTX][NKV], ke[NL][MAXCTX][NKV], vm[NL][MAXCTX][NKV], ve[NL][MAXCTX][NKV];
static int n_ctx = 0;

/* ------------------------------------------------------------------ primitives */
static inline int64_t rsr(int64_t x, int64_t s) {
    if (s > 0) {
        if (s > 62) s = 62;
        return (x + (1LL << (s - 1))) >> s;
    }
    return (int64_t)((uint64_t)x << (-s));
}
static inline int64_t sat32(int64_t x) { return x > VMAX ? VMAX : (x < VMIN ? VMIN : x); }
static inline int bitlength(int64_t x) { int b = 0; while (b < 63 && (x >> b) > 0) b++; return b; }
static inline int64_t clampi(int64_t x, int64_t lo, int64_t hi) { return x < lo ? lo : (x > hi ? hi : x); }

/* INT8 quantization of n values in groups of g: codes c, scale m (8-bit mantissa) and e (exponent) */
static int64_t mant_ceil(int64_t M, int e) {
    int64_t num = e >= 0 ? M : (M << (-e));
    int64_t den = 127LL << (e > 0 ? e : 0);
    return (num + den - 1) / den;
}
static void act_quant(const int64_t *x, int n, int g, int8_t *c, int32_t *m, int32_t *e) {
    for (int k = 0; k < n / g; k++) {
        int64_t M = 0;
        for (int i = 0; i < g; i++) { int64_t a = x[k * g + i] < 0 ? -x[k * g + i] : x[k * g + i]; if (a > M) M = a; }
        int zero = M == 0;
        if (zero) M = 1;
        int ee = bitlength(M) - 15;
        int64_t mm = mant_ceil(M, ee);
        if (mm > 255) { ee++; mm = mant_ceil(M, ee); }
        m[k] = (int32_t)mm; e[k] = ee;
        for (int i = 0; i < g; i++)
            c[k * g + i] = zero ? 0 : (int8_t)clampi(rsr(x[k * g + i] * RECIP_Q[mm], 22 + ee), -127, 127);
    }
}

/* y = W x  (x given as INT8 codes + group scales) */
static void gemv(const Mat *W, const int8_t *xc, const int32_t *xm, const int32_t *xe, int64_t *y) {
    const int G = W->groups;
    for (uint32_t r = 0; r < W->rows; r++) {
        const uint8_t *row = W->data + (size_t)r * W->row_bytes;
        const uint16_t *sc = (const uint16_t *)row;
        const uint8_t *codes = row + W->scale_bytes;
        int64_t acc = 0;
        for (int g = 0; g < G; g++) {
            int32_t S = 0;
            if (W->bits == 8) {
                const int8_t *w = (const int8_t *)codes + g * 32;
                for (int i = 0; i < 32; i++) S += (int32_t)w[i] * xc[g * 32 + i];
            } else {
                const uint8_t *w = codes + g * 16;
                for (int i = 0; i < 16; i++) {
                    int lo = w[i] & 0xF, hi = w[i] >> 4;
                    lo = lo >= 8 ? lo - 16 : lo; hi = hi >= 8 ? hi - 16 : hi;
                    S += lo * xc[g * 32 + 2 * i] + hi * xc[g * 32 + 2 * i + 1];
                }
            }
            int mw = (sc[g] & 0x7F) | 0x80, Ew = (sc[g] >> 7) & 0xFF;
            int64_t t = (int64_t)S * mw * xm[g];
            acc += rsr(t, 126 - Ew - xe[g]);
        }
        y[r] = sat32(rsr(acc, F_A - F_V));
    }
}

/* optional hook: when set, every matrix-vector product goes to it (e.g. the FPGA) instead of gemv() */
typedef void (*gemv_hook_t)(int mat, const int8_t *xc, const int32_t *xm, const int32_t *xe, int64_t *y);
static gemv_hook_t gemv_hook = 0;

static void linear(int mat, const int64_t *x, int64_t *y) {
    static int8_t c[FF]; static int32_t m[FF / 32], e[FF / 32];
    act_quant(x, mats[mat].cols, 32, c, m, e);
    if (gemv_hook) gemv_hook(mat, c, m, e, y);
    else gemv(&mats[mat], c, m, e, y);
}

static void rmsnorm(const int64_t *h, const int32_t *w, int64_t *x) {
    int64_t ss = 0;
    for (int i = 0; i < D; i++) { int64_t hs = rsr(h[i], 6); ss += hs * hs; }
    ss += EPS_INT;
    int k = bitlength(ss) - 32;
    if (k & 1) k++;
    int64_t mant = k >= 0 ? (ss >> k) : (ss << (-k));
    int64_t y0 = RSQRT_LUT[mant >> 24];
    int64_t t = (mant * y0) >> 32;
    int64_t t2 = (t * y0) >> 23;
    int64_t y1 = (y0 * ((3LL << 23) - t2)) >> 24;
    int64_t G = 24 * y1;
    for (int i = 0; i < D; i++) x[i] = rsr(rsr(h[i] * w[i], F_W) * G, 31 + k / 2);
}

static int64_t sin_q(int64_t r) {
    int64_t idx = r >> 20, fr = (r >> 10) & 1023, a = SIN_LUT[idx];
    return a + (((SIN_LUT[idx + 1] - a) * fr + 512) >> 10);
}
static void rope_cs(int pos, int64_t *cs, int64_t *sn) {
    for (int i = 0; i < HD / 2; i++) {
        uint64_t phase = ((uint64_t)pos * PHASE_STEP[i]) & 0xFFFFFFFFULL;
        int quad = (int)(phase >> 30);
        int64_t r = (int64_t)(phase & ((1ULL << 30) - 1));
        int64_t sr = sin_q(r), cr = sin_q((1LL << 30) - r);
        int64_t s4[4] = {sr, cr, -sr, -cr}, c4[4] = {cr, -sr, -cr, sr};
        sn[i] = s4[quad]; cs[i] = c4[quad];
    }
}
static void rope(int64_t *x, int nh, const int64_t *cs, const int64_t *sn) {
    for (int h = 0; h < nh; h++) {
        int64_t *v = x + h * HD;
        for (int i = 0; i < HD / 2; i++) {
            int64_t a = v[i], b = v[i + 32];
            v[i] = rsr(a * cs[i] - b * sn[i], 16);
            v[i + 32] = rsr(b * cs[i] + a * sn[i], 16);
        }
    }
}

static int64_t silu_mul1(int64_t g, int64_t u) {
    int64_t z = g + (16LL << F_V), sig;
    if (z < 0) sig = 0;
    else if (z >= (32LL << F_V)) sig = 65536;
    else { int64_t idx = z >> 8, fr = z & 255, a = SIG_LUT[idx]; sig = a + (((SIG_LUT[idx + 1] - a) * fr + 128) >> 8); }
    int64_t silu = rsr(g * sig, 16);
    return sat32(rsr(silu * u, F_V));
}

static int64_t exp_neg(int64_t d) {
    int64_t z = rsr(d * L2E, 30);
    int64_t n = z >> 16, f = z & 0xFFFF;
    int64_t idx = f >> 8, fr = f & 255, a = EXP2_LUT[idx];
    int64_t e2 = a + (((EXP2_LUT[idx + 1] - a) * fr + 128) >> 8);
    return rsr(e2, -n - 1);
}

/* one query position (n_ctx keys already in the cache, current token included) */
static void attention(int l, const int64_t *q, int64_t *out) {
    static int64_t score[MAXCTX];
    const int T = n_ctx;
    for (int h = 0; h < NH; h++) {
        int kv = h / 3;
        const int64_t *qh = q + h * HD;
        int64_t mx = INT64_MIN;
        for (int s = 0; s < T; s++) {
            int64_t dot = 0;
            for (int i = 0; i < HD; i++) dot += qh[i] * kc[l][s][kv][i];
            score[s] = rsr(dot * km[l][s][kv], 15 - ke[l][s][kv]);
            if (score[s] > mx) mx = score[s];
        }
        int64_t lsum = 0, acc[HD] = {0};
        for (int s = 0; s < T; s++) {
            int64_t d = score[s] - mx;
            if (d < D_MIN) d = D_MIN;
            int64_t p = exp_neg(d);
            lsum += p;
            int64_t w = rsr(p * vm[l][s][kv], 8 - ve[l][s][kv]);
            for (int i = 0; i < HD; i++) acc[i] += w * vc[l][s][kv][i];
        }
        int bl = bitlength(lsum);
        int64_t r = ((1LL << (bl + 15)) + (lsum >> 1)) / lsum;
        for (int i = 0; i < HD; i++) out[h * HD + i] = rsr(acc[i] * r, bl + 7);
    }
}

/* ------------------------------------------------------------------ one token */
static void forward(int id, int64_t *logits) {
    static int64_t h[D], x[D], q[D], k[NKV * HD], v[NKV * HD], a[D], y[D], g[FF], u[FF], mm[FF];
    static int64_t cs[HD / 2], sn[HD / 2];
    const int pos = n_ctx;
    rope_cs(pos, cs, sn);
    const uint8_t *er = emb + (size_t)id * 584;
    uint16_t es = (uint16_t)(er[0] | (er[1] << 8));
    int me = (es & 0x7F) | 0x80, Ee = (es >> 7) & 0xFF;
    for (int i = 0; i < D; i++) h[i] = rsr((int64_t)((int8_t)er[8 + i]) * me, 120 - Ee);
    n_ctx++;
    for (int l = 0; l < NL; l++) {
        const int b = l * 7;
        rmsnorm(h, norms + (2 * l) * D, x);
        linear(b + 0, x, q); linear(b + 1, x, k); linear(b + 2, x, v);
        rope(q, NH, cs, sn); rope(k, NKV, cs, sn);
        for (int j = 0; j < NKV; j++) {
            int32_t m1, e1;
            act_quant(k + j * HD, HD, HD, kc[l][pos][j], &m1, &e1); km[l][pos][j] = m1; ke[l][pos][j] = e1;
            act_quant(v + j * HD, HD, HD, vc[l][pos][j], &m1, &e1); vm[l][pos][j] = m1; ve[l][pos][j] = e1;
        }
        attention(l, q, a);
        linear(b + 3, a, y);
        for (int i = 0; i < D; i++) h[i] = sat32(h[i] + y[i]);
        rmsnorm(h, norms + (2 * l + 1) * D, x);
        linear(b + 4, x, g); linear(b + 5, x, u);
        for (int i = 0; i < FF; i++) mm[i] = silu_mul1(g[i], u[i]);
        linear(b + 6, mm, y);
        for (int i = 0; i < D; i++) h[i] = sat32(h[i] + y[i]);
    }
    rmsnorm(h, norms + 60 * D, x);
    linear(210, x, logits);
}

/* top-k: largest logit first, ties -> lower id */
static void topk40(const int64_t *lg, int32_t *ids, int32_t *vals) {
    int n = 0;
    for (int i = 0; i < VOCAB; i++) {
        if (n == 40 && lg[i] <= vals[39]) continue;
        int j = n < 40 ? n++ : 39;
        while (j > 0 && lg[i] > vals[j - 1]) { ids[j] = ids[j - 1]; vals[j] = vals[j - 1]; j--; }
        ids[j] = i; vals[j] = (int32_t)lg[i];
    }
}

static uint8_t *load_file(const char *p, size_t *n) {
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(1); }
    fseek(f, 0, SEEK_END); *n = ftell(f); fseek(f, 0, SEEK_SET);
    uint8_t *b = malloc(*n);
    if (fread(b, 1, *n, f) != *n) { perror("read"); exit(1); }
    fclose(f);
    return b;
}

static void load_weights_mem(const uint8_t *b) {
    if (memcmp(b, "TCZ2WGT1", 8)) { fprintf(stderr, "bad magic\n"); exit(1); }
    uint64_t off_dir, off_emb, off_norm;
    memcpy(&off_dir, b + 44, 8); memcpy(&off_emb, b + 52, 8); memcpy(&off_norm, b + 60, 8);
    for (int i = 0; i < NMAT; i++) {
        const uint8_t *de = b + off_dir + 32 * i;
        uint64_t off; memcpy(&off, de + 16, 8);
        const uint8_t *mh = b + off;
        if (memcmp(mh, "MATX", 4)) { fprintf(stderr, "bad matrix %d\n", i); exit(1); }
        uint32_t f[7]; memcpy(f, mh + 4, 28);
        mats[i] = (Mat){f[1], f[2], f[3], f[4], f[5], f[6], mh + 64};
    }
    emb = b + off_emb;
    norms = (const int32_t *)(b + off_norm);
}

static void load_weights(const char *p) {
    size_t n;
    load_weights_mem(load_file(p, &n));
}

#ifndef GOLDEN_NO_MAIN
int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: golden weights.bin ids.bin out.bin [full|top40] | weights.bin --bench N\n"); return 1; }
    load_weights(argv[1]);
    static int64_t logits[VOCAB];
    if (!strcmp(argv[2], "--bench")) {
        int N = argc > 3 ? atoi(argv[3]) : 32;
        struct timespec t0, t1;
        clock_gettime(CLOCK_MONOTONIC, &t0);
        for (int i = 0; i < N; i++) forward(1 + i, logits);
        clock_gettime(CLOCK_MONOTONIC, &t1);
        double ms = ((t1.tv_sec - t0.tv_sec) * 1e3 + (t1.tv_nsec - t0.tv_nsec) / 1e6) / N;
        printf("%.2f ms/token (%.2f tok/s), single thread\n", ms, 1000.0 / ms);
        return 0;
    }
    size_t n;
    int32_t *ids = (int32_t *)load_file(argv[2], &n);
    int T = (int)(n / 4);
    int top = argc > 4 && !strcmp(argv[4], "top40");
    FILE *fo = fopen(argv[3], "wb");
    for (int t = 0; t < T; t++) {
        forward(ids[t], logits);
        if (top) {
            int32_t ti[40], tv[40];
            topk40(logits, ti, tv);
            for (int j = 0; j < 40; j++) { fwrite(&ti[j], 4, 1, fo); fwrite(&tv[j], 4, 1, fo); }
        } else {
            static int32_t l32[VOCAB];
            for (int i = 0; i < VOCAB; i++) l32[i] = (int32_t)logits[i];
            fwrite(l32, 4, VOCAB, fo);
        }
    }
    fclose(fo);
    return 0;
}
#endif
