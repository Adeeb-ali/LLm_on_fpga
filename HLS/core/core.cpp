// TinyChat-Z2 v2: tinychat_core -- one SmolLM2-135M token per call, entirely on the FPGA.
// Every operation is a copy of software_work/golden/c/golden.c (bit-exact); tables come from the same tables.h.
#include "core.h"

#include <hls_stream.h>
#include <stdint.h>

#include "tables.h"

// ===================================================================== integer helpers (golden.c)
static int64_t rsr(int64_t x, int s) {
#pragma HLS INLINE
    if (s > 0) {
        if (s > 62) s = 62;
        return (x + ((int64_t)1 << (s - 1))) >> s;
    }
    return (int64_t)((uint64_t)x << (-s));
}
static int64_t sat32(int64_t x) {
#pragma HLS INLINE
    return x > 2147483647LL ? 2147483647LL : (x < -2147483648LL ? -2147483648LL : x);
}
static int bitlen(uint64_t x) {
#pragma HLS INLINE
    ap_uint<64> v = x;
    return x == 0 ? 0 : 64 - (int)v.countLeadingZeros();
}
static unsigned mul_small(unsigned a, unsigned b) {   // a*b for b < 256: one adder, no DSP
    unsigned r = 0;
mul_small_loop:
    for (int k = 0; k < 8; k++) {
#pragma HLS PIPELINE off
        if ((b >> k) & 1) r += a << k;
    }
    return r;
}

// Wide signed products are computed as |a| * |b| (unsigned) with the sign applied after the multiplier. Vivado 2026.1
// splits a wide signed product over several DSPs with a slice that carries only sign bits, and in this design it
// dropped that slice's input registers (rmsnorm x_loop used the sign of the element two clocks later on the board,
// while RTL co-simulation was exact). Unsigned operands have no sign-only slice.
template <int W> static ap_uint<W> mag(ap_int<W> a) {
#pragma HLS INLINE
    return a < 0 ? (ap_uint<W>)(-a) : (ap_uint<W>)a;
}

// Unsigned a * b built from one-DSP partial products (24-bit A chunks x 17- or 16-bit B chunks).
// The chunk shifts are multiples of 24 and 16, never 17, so Vivado cannot fuse the products into
// PCIN>>17 DSP cascades: on this Vivado those cascades come out with misaligned input registers on the
// board (the product mixes operands of neighbouring loop iterations).
template <int WA, int WB> static ap_uint<WA + WB> umul(ap_uint<WA> a, ap_uint<WB> b) {
#pragma HLS INLINE
    const int CB = WB <= 17 ? 17 : 16;
    const int NA = (WA + 23) / 24, NB = (WB + CB - 1) / CB;
    ap_uint<WA + WB> s = 0;
    for (int i = 0; i < NA; i++) {
#pragma HLS UNROLL
        for (int j = 0; j < NB; j++) {
#pragma HLS UNROLL
            const ap_uint<24> ai = a >> (24 * i);
            const ap_uint<17> bj = (b >> (CB * j)) & ((1u << CB) - 1);
            ap_uint<41> p = ai * bj;
#pragma HLS BIND_OP variable = p op = mul impl = dsp latency = 3
            s += (ap_uint<WA + WB>)p << (24 * i + CB * j);
        }
    }
    return s;
}

// ===================================================================== activation quantization (INT8, group 32)
struct XQ {          // one copy of the quantized input per port (each port's MAC stage reads its own)
    xword_t xw[NP][MAX_COLS / 16];
    ap_uint<8> xm[NP][MAX_G];
    ap_int<8> xe[NP][MAX_G];
};

// ceil(M / (127 * 2^e)) exactly, as golden mant_ceil(); = ceil(ceil(M / 2^e) / 127) for e >= 0
static int64_t mant_ceil(int64_t M, int e) {
#pragma HLS INLINE
    // n <= 2^15 always (callers pass e = bitlen(M) - 15 or one more), so 17 bits hold n + 126:
    // a narrow constant division (one small multiply) instead of a 40-bit DSP cascade
    const ap_uint<17> n = e >= 0 ? (uint64_t)((M + ((int64_t)1 << e) - 1) >> e) : (uint64_t)(M << (-e));
    return (int64_t)((n + 126) / 127);
}

// group scale (m, e) of a group max M (golden act_quant)
static void group_scale(int64_t M, int &m, int &e, bool &zero) {
#pragma HLS INLINE off
    zero = M == 0;
    if (zero) M = 1;
    int ee = bitlen(M) - 15;
    int64_t mm = mant_ceil(M, ee);
    if (mm > 255) { ee++; mm = mant_ceil(M, ee); }
    m = (int)mm;
    e = ee;
}

static ap_int<8> code_of(int64_t x, int m, int e, bool zero) {
#pragma HLS INLINE
    if (zero) return 0;
    const ap_int<48> xs = x;
    const ap_uint<48> xa = mag<48>(xs);
    const ap_uint<65> pm = umul<48, 17>(xa, (ap_uint<17>)RECIP_Q[m]);
    const int64_t xr = xs < 0 ? -(int64_t)pm : (int64_t)pm;
    int64_t c = rsr(xr, 22 + e);
    return c < -127 ? -127 : (c > 127 ? 127 : c);
}

static void quant_input(const int64_t x[MAX_COLS], unsigned n, XQ &q) {
    const unsigned G = n / 32;
grp_loop:
    for (unsigned g = 0; g < G; g++) {
#pragma HLS LOOP_TRIPCOUNT min = 18 max = 48
        int64_t M = 0;
    max_loop:
        for (int i = 0; i < 32; i++) {
#pragma HLS PIPELINE II = 1
            const ap_int<48> v = x[g * 32 + i];
            const ap_uint<48> a = v < 0 ? (ap_uint<48>)(-v) : (ap_uint<48>)v;
            if (a > (ap_uint<48>)M) M = a;
        }
        int m, e;
        bool zero;
        group_scale(M, m, e, zero);
        for (int p = 0; p < NP; p++) {
#pragma HLS UNROLL
            q.xm[p][g] = m;
            q.xe[p][g] = e;
        }
        xword_t lo = 0, hi = 0;
    code_loop:
        for (int i = 0; i < 32; i++) {
#pragma HLS PIPELINE II = 1
            ap_int<8> c = code_of(x[g * 32 + i], m, e, zero);
            if (i < 16) lo.range(8 * i + 7, 8 * i) = (ap_uint<8>)c;
            else hi.range(8 * (i - 16) + 7, 8 * (i - 16)) = (ap_uint<8>)c;
        }
        for (int p = 0; p < NP; p++) {
#pragma HLS UNROLL
            q.xw[p][2 * g] = lo;
            q.xw[p][2 * g + 1] = hi;
        }
    }
}

// ===================================================================== GEMV (NP ports, as the verified v1 engine)
struct grp_t {
    ap_int<24> S;
    ap_uint<16> sw;
    ap_uint<8> xm;
    ap_int<8> xe;
    bool last;
};

static void mac_stage(const word_t *w, unsigned start, unsigned rows, unsigned G, unsigned sb, unsigned bpr, bool b8,
                      const xword_t xw[MAX_COLS / 16], const ap_uint<8> xm[MAX_G], const ap_int<8> xe[MAX_G],
                      hls::stream<grp_t> &out) {
    const unsigned total = mul_small(rows, bpr);
    ap_uint<16> sc[2][MAX_G];
#pragma HLS ARRAY_PARTITION variable = sc type = cyclic factor = 4 dim = 2
    unsigned b = 0;
    ap_uint<1> p = 0;
    ap_int<24> S = 0;
beat_loop:
    for (unsigned i = 0; i < total; i++) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = 3696 max = 946176
#pragma HLS DEPENDENCE variable = sc type = inter false
        word_t v = w[start + i];
        if (b < sb) {
            for (int k = 0; k < 4; k++) {
#pragma HLS UNROLL
                sc[p][b * 4 + k] = v.range(16 * k + 15, 16 * k);
            }
        } else {
            const unsigned cb = b - sb;
            const xword_t xv = xw[b8 ? (cb >> 1) : cb];
            ap_int<20> part = 0;
            if (b8) {
                const ap_uint<64> xh = (cb & 1) ? xv.range(127, 64) : xv.range(63, 0);
                for (int k = 0; k < 8; k++) {
#pragma HLS UNROLL
                    ap_int<8> wk = v.range(8 * k + 7, 8 * k);
                    ap_int<8> xk = xh.range(8 * k + 7, 8 * k);
                    ap_int<16> pr = wk * xk;
#pragma HLS BIND_OP variable = pr op = mul impl = dsp
                    part += pr;
                }
            } else {
                for (int k = 0; k < 16; k++) {
#pragma HLS UNROLL
                    ap_int<4> wk = v.range(4 * k + 3, 4 * k);
                    ap_int<8> xk = xv.range(8 * k + 7, 8 * k);
                    ap_int<12> pr = wk * xk;
#pragma HLS BIND_OP variable = pr op = mul impl = fabric
                    part += pr;
                }
            }
            const ap_int<24> Sn = S + part;
            const bool gend = b8 ? ((cb & 3) == 3) : ((cb & 1) == 1);
            if (gend) {
                const unsigned g = b8 ? (cb >> 2) : (cb >> 1);
                grp_t e;
                e.S = Sn; e.sw = sc[p][g]; e.xm = xm[g]; e.xe = xe[g]; e.last = (b == bpr - 1);
                out.write(e);
                S = 0;
            } else {
                S = Sn;
            }
        }
        if (b == bpr - 1) { b = 0; p = ~p; } else { b++; }
    }
}

static void acc_stage(hls::stream<grp_t> &in, hls::stream<ap_int<32> > &y, unsigned rows, unsigned G) {
    const unsigned n = mul_small(rows, G);
    ap_int<64> acc = 0;
acc_loop:
    for (unsigned i = 0; i < n; i++) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = 864 max = 221184
        grp_t e = in.read();
        const ap_uint<8> mw = e.sw.range(6, 0) | 0x80;
        const int Ew = e.sw.range(14, 7);
        ap_uint<16> ms = mw * e.xm;
#pragma HLS BIND_OP variable = ms op = mul impl = fabric latency = 1
        const ap_int<40> t = ap_int<40>(e.S) * ms;
        const ap_int<64> acc_n = acc + rsr(t, 126 - Ew - int(e.xe));
        if (e.last) {
            y.write(sat32(rsr(acc_n, 8)));
            acc = 0;
        } else {
            acc = acc_n;
        }
    }
}

// collects the NP output streams: into dst (normal matrix) or into the running top-40 (output head).
// Top-40 = sorted (value desc, id asc), the golden order. A new candidate is compared with the 40th entry in one
// cycle; only winners (about 300 of 49152 rows) run the 40-step insertion, so one comparator is enough.
static bool ranks_above(int32_t va, int32_t ia, int32_t vb, int32_t ib) {
#pragma HLS INLINE
    return va > vb || (va == vb && ia < ib);
}

static void collector(hls::stream<ap_int<32> > ys[NP], unsigned rows_p, bool head, int32_t dst[FF],
                      int32_t tk_id[40], int32_t tk_val[40]) {
    int32_t ti[40], tv[40];
#pragma HLS BIND_STORAGE variable = ti type = ram_2p impl = lutram
#pragma HLS BIND_STORAGE variable = tv type = ram_2p impl = lutram
    int n = 0;
    int32_t last_v = 0, last_i = 0;      // copy of entry 39 (the admission threshold)
    const unsigned total = rows_p * NP;
col_loop:
    for (unsigned k = 0; k < total; k++) {
#pragma HLS LOOP_TRIPCOUNT min = 192 max = 49152
        const unsigned p = k % NP, i = k / NP;
        const int32_t v = ys[p].read();
        const int32_t id = p * rows_p + i;
        if (!head) {
            dst[id] = v;
        } else if (n < 40 || ranks_above(v, id, last_v, last_i)) {
            int j = n < 40 ? n : 39;          // slot freed at the end, then bubble the new entry up
        ins_loop:
            while (j > 0 && ranks_above(v, id, tv[j - 1], ti[j - 1])) {
#pragma HLS LOOP_TRIPCOUNT min = 0 max = 39
#pragma HLS PIPELINE II = 2
                ti[j] = ti[j - 1];
                tv[j] = tv[j - 1];
                j--;
            }
            ti[j] = id;
            tv[j] = v;
            if (n < 40) n++;
            last_v = tv[39];
            last_i = ti[39];
        }
    }
    if (head) {
        for (int j = 0; j < 40; j++) {
#pragma HLS PIPELINE II = 1
            tk_id[j] = ti[j];
            tk_val[j] = tv[j];
        }
    }
}

struct MatInfo {
    unsigned data;  // word offset of row 0
    unsigned rows, cols, bits, G, sb, bpr;
};

static MatInfo mat_info(const word_t *w, int i) {
    // directory entry at byte 128 + 32 i: u32 id | u32 bits | u32 rows | u32 cols | u64 offset | u64 bytes
    word_t e0 = w[16 + 4 * i], e1 = w[16 + 4 * i + 1], e2 = w[16 + 4 * i + 2];
    MatInfo m;
    m.bits = e0.range(63, 32);
    m.rows = e1.range(31, 0);
    m.cols = e1.range(63, 32);
    m.data = (unsigned)(e2 >> 3) + 8;                // + 64-byte matrix header
    m.G = m.cols / 32;
    m.sb = (m.G + 3) / 4;
    m.bpr = m.sb + (m.bits == 8 ? m.cols / 8 : m.cols / 16);
    return m;
}

static void gemv_df(const word_t *w0, const word_t *w1, const word_t *w2, const word_t *w3,
                    unsigned s0, unsigned s1, unsigned s2, unsigned s3, unsigned rows_p, unsigned G, unsigned sb,
                    unsigned bpr, bool b8, const XQ &q, bool head, int32_t dst[FF], int32_t tk_id[40],
                    int32_t tk_val[40]) {
#pragma HLS DATAFLOW
    hls::stream<grp_t, 16> g0, g1, g2, g3;
    hls::stream<ap_int<32>, 64> ys[NP];
    mac_stage(w0, s0, rows_p, G, sb, bpr, b8, q.xw[0], q.xm[0], q.xe[0], g0);
    mac_stage(w1, s1, rows_p, G, sb, bpr, b8, q.xw[1], q.xm[1], q.xe[1], g1);
    mac_stage(w2, s2, rows_p, G, sb, bpr, b8, q.xw[2], q.xm[2], q.xe[2], g2);
    mac_stage(w3, s3, rows_p, G, sb, bpr, b8, q.xw[3], q.xm[3], q.xe[3], g3);
    acc_stage(g0, ys[0], rows_p, G);
    acc_stage(g1, ys[1], rows_p, G);
    acc_stage(g2, ys[2], rows_p, G);
    acc_stage(g3, ys[3], rows_p, G);
    collector(ys, rows_p, head, dst, tk_id, tk_val);
}

static void gemv(const word_t *w0, const word_t *w1, const word_t *w2, const word_t *w3, int mi, const XQ &q,
                 int32_t dst[FF], bool head, int32_t tk_id[40], int32_t tk_val[40]) {
    MatInfo m = mat_info(w0, mi);
    const unsigned rows_p = m.rows / NP;
    const unsigned stride = mul_small(rows_p, m.bpr);     // words per port share (rows_p * bpr)
    gemv_df(w0, w1, w2, w3, m.data, m.data + stride, m.data + 2 * stride, m.data + 3 * stride, rows_p, m.G, m.sb,
            m.bpr, m.bits == 8, q, head, dst, tk_id, tk_val);
}

// ===================================================================== vector unit (golden.c)
static void embed(const word_t *w, unsigned emb_word, unsigned token, int32_t h[D]) {
    const unsigned base = emb_word + token * 73;            // 584-byte rows
    word_t w0 = w[base];
    const int me = (int)(w0.range(6, 0)) | 0x80, Ee = w0.range(14, 7);
    word_t v = 0;
emb_loop:
    for (int i = 0; i < D; i++) {
#pragma HLS PIPELINE II = 1
        if ((i & 7) == 0) v = w[base + 1 + i / 8];
        ap_int<8> c = v.range(8 * (i & 7) + 7, 8 * (i & 7));
        h[i] = (int32_t)rsr((int64_t)c * me, 120 - Ee);
    }
}

static void rmsnorm(const word_t *w, unsigned norm_word, int k_norm, const int32_t h[D], int64_t x[MAX_COLS]) {
    int32_t nw[D];
    const unsigned base = norm_word + k_norm * (D / 2);
nw_loop:
    for (int i = 0; i < D / 2; i++) {
#pragma HLS PIPELINE II = 1
        word_t v = w[base + i];
        nw[2 * i] = (int32_t)v.range(31, 0);
        nw[2 * i + 1] = (int32_t)v.range(63, 32);
    }
    int64_t ss = 0;
ss_loop:
    for (int i = 0; i < D; i++) {
#pragma HLS PIPELINE II = 1
        const ap_int<26> hs = rsr(h[i], 6);
        const ap_uint<26> ha = mag<26>(hs);
        const ap_uint<52> sq = umul<26, 26>(ha, ha);
        ss += (int64_t)sq;
    }
    ss += EPS_INT;
    int k = bitlen(ss) - 32;
    if (k & 1) k++;
    int64_t mant = k >= 0 ? (ss >> k) : (ss << (-k));
    const ap_uint<33> mn = mant;
    const ap_uint<26> y0 = RSQRT_LUT[mant >> 24];
    const ap_uint<59> p1 = umul<33, 26>(mn, y0);
    const ap_uint<28> t = p1 >> 32;
    const ap_uint<54> p2 = umul<28, 26>(t, y0);
    const ap_int<30> t2 = (ap_int<30>)(p2 >> 23);
    const ap_int<30> f3 = (ap_int<30>)(3LL << 23) - t2;
    const ap_uint<30> f3a = mag<30>(f3);
    const ap_uint<56> p3m = umul<30, 26>(f3a, y0);
    const ap_int<57> p3 = f3 < 0 ? (ap_int<57>)(-(ap_int<57>)p3m) : (ap_int<57>)p3m;
    const int64_t y1 = (int64_t)(p3 >> 24);
    const ap_int<32> G = 24 * y1;
    const ap_uint<32> Ga = mag<32>(G);
    const int sh = 31 + k / 2;
x_loop:
    for (int i = 0; i < D; i++) {
#pragma HLS PIPELINE II = 1
        const ap_int<32> hv = h[i], nv = nw[i];
        const ap_uint<32> ha = mag<32>(hv), na = mag<32>(nv);
        const ap_uint<64> hm = umul<32, 32>(ha, na);
        const int64_t hw = ((hv < 0) != (nv < 0)) ? -(int64_t)hm : (int64_t)hm;
        const ap_int<41> g = rsr(hw, F_W);
        const ap_uint<41> ga = mag<41>(g);
        const ap_uint<73> gm = umul<41, 32>(ga, Ga);
        const int64_t gG = ((g < 0) != (G < 0)) ? -(int64_t)gm : (int64_t)gm;
        x[i] = rsr(gG, sh);
    }
}

static int64_t sin_q(int64_t r) {
#pragma HLS INLINE
    int64_t idx = r >> 20, fr = (r >> 10) & 1023, a = SIN_LUT[idx];
    const ap_uint<17> d = SIN_LUT[idx + 1] - a;         // table steps are 0..101
    const ap_uint<27> df = d * (ap_uint<10>)fr;
    return a + (((int64_t)df + 512) >> 10);
}
static void rope_cs(unsigned pos, int64_t cs[HD / 2], int64_t sn[HD / 2]) {
    for (int i = 0; i < HD / 2; i++) {
#pragma HLS PIPELINE II = 1
        const ap_uint<41> pp = umul<30, 11>((ap_uint<30>)PHASE_STEP[i], (ap_uint<11>)pos);
        uint64_t phase = (uint64_t)pp & 0xFFFFFFFFULL;
        int quad = (int)(phase >> 30);
        int64_t r = (int64_t)(phase & ((1ULL << 30) - 1));
        int64_t sr = sin_q(r), cr = sin_q((1LL << 30) - r);
        sn[i] = quad == 0 ? sr : quad == 1 ? cr : quad == 2 ? -sr : -cr;
        cs[i] = quad == 0 ? cr : quad == 1 ? -sr : quad == 2 ? -cr : sr;
    }
}
static ap_int<51> smul_32_18(ap_int<32> a, ap_int<18> b) {
#pragma HLS INLINE
    const ap_uint<32> aa = mag<32>(a);
    const ap_uint<18> ba = mag<18>(b);
    const ap_uint<50> p = umul<18, 32>(ba, aa);
    const ap_int<51> ps = p;
    return ((a < 0) != (b < 0)) ? (ap_int<51>)(-ps) : ps;
}
static void rope(int64_t x[D], int nh, const int64_t cs[HD / 2], const int64_t sn[HD / 2]) {
    for (int h = 0; h < nh; h++) {
#pragma HLS LOOP_TRIPCOUNT min = 3 max = 9
        for (int i = 0; i < HD / 2; i++) {
#pragma HLS PIPELINE II = 2
            const ap_int<32> a = x[h * HD + i], b = x[h * HD + i + 32];
            const ap_int<18> c = cs[i], s_ = sn[i];
            const ap_int<51> ac = smul_32_18(a, c);
            const ap_int<51> bs = smul_32_18(b, s_);
            const ap_int<51> bc = smul_32_18(b, c);
            const ap_int<51> as_ = smul_32_18(a, s_);
            x[h * HD + i] = rsr((int64_t)(ac - bs), 16);
            x[h * HD + i + 32] = rsr((int64_t)(bc + as_), 16);
        }
    }
}

static int64_t silu_mul1(int64_t g, int64_t u) {
#pragma HLS INLINE
    int64_t z = g + (16LL << F_V), sig;
    if (z < 0) sig = 0;
    else if (z >= (32LL << F_V)) sig = 65536;
    else {
        int64_t idx = z >> 8, fr = z & 255, a = SIG_LUT[idx];
        const ap_uint<17> d = SIG_LUT[idx + 1] - a;     // table steps are 0..256
        const ap_uint<25> df = d * (ap_uint<8>)fr;
        sig = a + (((int64_t)df + 128) >> 8);
    }
    const ap_int<32> gv = g;
    const ap_uint<32> gva = mag<32>(gv);
    const ap_uint<49> gsm = umul<32, 17>(gva, (ap_uint<17>)sig);   // 0 <= sig <= 65536
    const int64_t gs = gv < 0 ? -(int64_t)gsm : (int64_t)gsm;
    const ap_int<34> silu = rsr(gs, 16);
    const ap_int<32> uv = u;
    const ap_uint<34> sa = mag<34>(silu);
    const ap_uint<32> ua = mag<32>(uv);
    const ap_uint<66> sum_ = umul<34, 32>(sa, ua);
    const int64_t su = ((silu < 0) != (uv < 0)) ? -(int64_t)sum_ : (int64_t)sum_;
    return sat32(rsr(su, F_V));
}

static int64_t exp_neg(int64_t d) {
#pragma HLS INLINE
    const ap_int<23> ds = d;
    const ap_uint<23> da = mag<23>(ds);
    const ap_uint<54> dm = umul<23, 31>(da, (ap_uint<31>)L2E);
    const int64_t dl = ds < 0 ? -(int64_t)dm : (int64_t)dm;
    int64_t z = rsr(dl, 30);
    int64_t n = z >> 16, f = z & 0xFFFF;
    int64_t idx = f >> 8, fr = f & 255, a = EXP2_LUT[idx];
    const ap_uint<17> st = EXP2_LUT[idx + 1] - a;        // table steps are 22744..45365
    const ap_uint<25> df = st * (ap_uint<8>)fr;
    int64_t e2 = a + (((int64_t)df + 128) >> 8);
    return rsr(e2, (int)(-n - 1));
}

// INT8 quantization of one head vector (group 64): codes packed into 8 words + scale (m, e)
static void quant_head(const int64_t v[HD], word_t codes[KV_ROW_WORDS], int &m, int &e) {
    int64_t M = 0;
    for (int i = 0; i < HD; i++) {
#pragma HLS PIPELINE II = 1
        int64_t a = v[i] < 0 ? -v[i] : v[i];
        if (a > M) M = a;
    }
    bool zero;
    group_scale(M, m, e, zero);
    for (int i = 0; i < HD; i++) {
#pragma HLS PIPELINE II = 1
        codes[i / 8].range(8 * (i % 8) + 7, 8 * (i % 8)) = (ap_uint<8>)code_of(v[i], m, e, zero);
    }
}

// floor(N / l) for N < l * 2^17 (always true here: N < 2^(bl+16) <= l * 2^17): 17-step restoring division,
// exactly the golden integer division, without a 64-bit divider
static int64_t recip_div(int64_t N, int64_t l) {
    ap_uint<52> R = N;
    ap_uint<17> q = 0;
div_loop:
    for (int k = 16; k >= 0; k--) {
#pragma HLS PIPELINE off
        const ap_uint<52> d = (ap_uint<52>)l << k;
        if (R >= d) { R -= d; q[k] = 1; }
    }
    return (int64_t)q;
}

// ===================================================================== attention (GQA, two-pass softmax)
// Widths are exact for every int32 V-format input: q after RoPE < 2^33, dot < 2^48, p <= 2^24, w < 2^44.
typedef ap_int<34> q_t;
typedef ap_int<48> dot_t;
typedef ap_int<45> wv_t;

static void attention(word_t *kv, unsigned l, unsigned pos, const int64_t q[D], word_t kcur[NKV][KV_ROW_WORDS],
                      word_t vcur[NKV][KV_ROW_WORDS], word_t skcur, word_t svcur, int64_t out[D]) {
    word_t sk[MAXCTX], sv[MAXCTX];
    int64_t sc[3][MAXCTX];           // dot -> score -> (unused)
    wv_t wv[3][MAXCTX];              // softmax weight x V scale
#pragma HLS ARRAY_PARTITION variable = sc type = complete dim = 1
#pragma HLS ARRAY_PARTITION variable = wv type = complete dim = 1
    q_t qh[3][HD];
#pragma HLS ARRAY_PARTITION variable = qh type = complete dim = 1
#pragma HLS ARRAY_PARTITION variable = qh type = cyclic factor = 8 dim = 2
    int64_t acc[3][HD];
#pragma HLS ARRAY_PARTITION variable = acc type = complete dim = 1
#pragma HLS ARRAY_PARTITION variable = acc type = cyclic factor = 8 dim = 2

    const unsigned T = pos + 1;
scale_loop:
    for (unsigned s = 0; s < pos; s++) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = 1 max = 1023
        sk[s] = kv[KV_SK_OFF + l * MAXCTX + s];
    }
scale_loop_v:
    for (unsigned s = 0; s < pos; s++) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = 1 max = 1023
        sv[s] = kv[KV_SV_OFF + l * MAXCTX + s];
    }
    sk[pos] = skcur;
    sv[pos] = svcur;

head_loop:
    for (int j = 0; j < NKV; j++) {
    qload:
        for (int i = 0; i < HD; i++) {
#pragma HLS PIPELINE II = 1
            for (int hh = 0; hh < 3; hh++) {
                qh[hh][i] = (q_t)q[(3 * j + hh) * HD + i];
                acc[hh][i] = 0;
            }
        }
        // ---- pass 1: q.k for the 3 query heads of this KV head (one K word = 8 codes per clock)
        const unsigned kbase = KV_K_OFF + (l * NKV + j) * MAXCTX * KV_ROW_WORDS;
        dot_t dot[3] = {0, 0, 0};
    score_loop:
        for (unsigned i = 0; i < T * KV_ROW_WORDS; i++) {
#pragma HLS PIPELINE II = 2
#pragma HLS LOOP_TRIPCOUNT min = 8 max = 8192
            const unsigned s = i >> 3, t = i & 7;
            word_t kw = kv[kbase + i];
            if (s == pos) kw = kcur[j][t];
            for (int hh = 0; hh < 3; hh++) {
#pragma HLS UNROLL
                dot_t part = 0;
                for (int k = 0; k < 8; k++) {
#pragma HLS UNROLL
                    ap_int<8> c = kw.range(8 * k + 7, 8 * k);
                    const q_t qv = qh[hh][8 * t + k];
                    const ap_int<17> qhi = qv.range(33, 17);
                    const ap_int<18> qlo = (ap_uint<17>)qv.range(16, 0);
                    ap_int<25> phi = qhi * c;
#pragma HLS BIND_OP variable = phi op = mul impl = dsp latency = 3
                    ap_int<26> plo = qlo * c;
#pragma HLS BIND_OP variable = plo op = mul impl = dsp latency = 3
                    part += ((dot_t)phi << 17) + (dot_t)plo;
                }
                dot_t dn = dot[hh] + part;
                if (t == 7) { sc[hh][s] = dn; dot[hh] = 0; }
                else dot[hh] = dn;
            }
        }
        // ---- scores and max (one shared unit per head, one key per clock)
        int64_t mx[3] = {INT64_MIN, INT64_MIN, INT64_MIN};
    max_loop:
        for (unsigned i = 0; i < 3 * T; i++) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = 3 max = 3072
#pragma HLS DEPENDENCE variable = sc type = inter false
            const unsigned s = i / 3, hh = i % 3;
            const int km = (int)sk[s].range(16 * j + 7, 16 * j);
            const int ke = (int)(ap_int<8>)sk[s].range(16 * j + 15, 16 * j + 8);
            const dot_t sd = sc[hh][s];
            const ap_uint<48> sda = mag<48>(sd);
            const ap_uint<56> dkm = umul<48, 8>(sda, (ap_uint<8>)km);
            const int64_t dk = sd < 0 ? -(int64_t)dkm : (int64_t)dkm;
            int64_t score = rsr(dk, 15 - ke);
            sc[hh][s] = score;
            if (score > mx[hh]) mx[hh] = score;
        }
        // ---- softmax weights: p = exp(score - max), l = sum p, w = p * V scale
        int64_t lsum[3] = {0, 0, 0};
    exp_loop:
        for (unsigned i = 0; i < 3 * T; i++) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = 3 max = 3072
            const unsigned s = i / 3, hh = i % 3;
            const int vm = (int)sv[s].range(16 * j + 7, 16 * j);
            const int ve = (int)(ap_int<8>)sv[s].range(16 * j + 15, 16 * j + 8);
            int64_t d = sc[hh][s] - mx[hh];
            if (d < D_MIN) d = D_MIN;
            const int64_t p = exp_neg(d);
            lsum[hh] += p;
            ap_uint<33> pv = (ap_uint<25>)p * (ap_uint<8>)vm;
#pragma HLS BIND_OP variable = pv op = mul impl = dsp latency = 2
            wv[hh][s] = (wv_t)rsr((int64_t)pv, 8 - ve);
        }
        // ---- pass 2: sum of w x V codes
        const unsigned vbase = KV_V_OFF + (l * NKV + j) * MAXCTX * KV_ROW_WORDS;
    value_loop:
        for (unsigned i = 0; i < T * KV_ROW_WORDS; i++) {
#pragma HLS PIPELINE II = 2
#pragma HLS LOOP_TRIPCOUNT min = 8 max = 8192
#pragma HLS DEPENDENCE variable = acc type = inter false
            const unsigned s = i >> 3, t = i & 7;
            word_t vw = kv[vbase + i];
            if (s == pos) vw = vcur[j][t];
            for (int hh = 0; hh < 3; hh++) {
#pragma HLS UNROLL
                const wv_t w = wv[hh][s];
                for (int k = 0; k < 8; k++) {
#pragma HLS UNROLL
                    ap_int<8> c = vw.range(8 * k + 7, 8 * k);
                    // w = whi * 2^24 + wlo: two one-DSP products joined by a 24-bit shift (no PCIN>>17 cascade)
                    const ap_int<21> whi = w >> 24;
                    const ap_int<25> wlo = (ap_uint<24>)w.range(23, 0);
                    ap_int<29> phi = whi * c;
#pragma HLS BIND_OP variable = phi op = mul impl = dsp latency = 3
                    ap_int<33> plo = wlo * c;
#pragma HLS BIND_OP variable = plo op = mul impl = dsp latency = 3
                    const ap_int<53> pr = ((ap_int<53>)phi << 24) + plo;
                    acc[hh][8 * t + k] += pr;
                }
            }
        }
        // ---- normalize (one divider)
        for (int hh = 0; hh < 3; hh++) {
            const int bl = bitlen(lsum[hh]);
            const int64_t r = recip_div((((int64_t)1 << (bl + 15)) + (lsum[hh] >> 1)), lsum[hh]);
        norm_loop:
            for (int i = 0; i < HD; i++) {
#pragma HLS PIPELINE II = 1
                const ap_int<62> av = acc[hh][i];               // |acc| < 2^61 (T <= 1024 terms of < 2^51)
                const ap_uint<62> aa = mag<62>(av);
                const ap_uint<79> am = umul<62, 17>(aa, (ap_uint<17>)r);
                const int64_t ar = av < 0 ? -(int64_t)am : (int64_t)am;
                out[(3 * j + hh) * HD + i] = rsr(ar, bl + 7);
            }
        }
    }
}

// ===================================================================== top level: one token
int tinychat_core(const word_t *w0, const word_t *w1, const word_t *w2, const word_t *w3, word_t *kv, word_t *out,
                  unsigned token, unsigned pos, unsigned emb_word, unsigned norm_word) {
#pragma HLS INTERFACE mode = m_axi port = w0 bundle = gmem0 offset = slave depth = 8192 max_read_burst_length = 256 num_read_outstanding = 8 max_write_burst_length = 16
#pragma HLS INTERFACE mode = m_axi port = kv bundle = gmem0 offset = slave depth = 8192
#pragma HLS INTERFACE mode = m_axi port = out bundle = gmem0 offset = slave depth = 40
#pragma HLS INTERFACE mode = m_axi port = w1 bundle = gmem1 offset = slave depth = 8192 max_read_burst_length = 256 num_read_outstanding = 8
#pragma HLS INTERFACE mode = m_axi port = w2 bundle = gmem2 offset = slave depth = 8192 max_read_burst_length = 256 num_read_outstanding = 8
#pragma HLS INTERFACE mode = m_axi port = w3 bundle = gmem3 offset = slave depth = 8192 max_read_burst_length = 256 num_read_outstanding = 8
#pragma HLS INTERFACE mode = s_axilite port = w0 bundle = control
#pragma HLS INTERFACE mode = s_axilite port = w1 bundle = control
#pragma HLS INTERFACE mode = s_axilite port = w2 bundle = control
#pragma HLS INTERFACE mode = s_axilite port = w3 bundle = control
#pragma HLS INTERFACE mode = s_axilite port = kv bundle = control
#pragma HLS INTERFACE mode = s_axilite port = out bundle = control
#pragma HLS INTERFACE mode = s_axilite port = token bundle = control
#pragma HLS INTERFACE mode = s_axilite port = pos bundle = control
#pragma HLS INTERFACE mode = s_axilite port = emb_word bundle = control
#pragma HLS INTERFACE mode = s_axilite port = norm_word bundle = control
#pragma HLS INTERFACE mode = s_axilite port = return bundle = control

    if (pos >= MAXCTX) return 1;

    static int32_t h[D];
    static int64_t x[MAX_COLS];
    static int64_t qv[D], kvec[NKV * HD], vvec[NKV * HD], att[D];
    static int32_t y[FF], y2[FF];
    static XQ q;
#pragma HLS ARRAY_PARTITION variable = q.xw type = complete dim = 1
#pragma HLS ARRAY_PARTITION variable = q.xm type = complete dim = 1
#pragma HLS ARRAY_PARTITION variable = q.xe type = complete dim = 1
    int32_t tk_id[40], tk_val[40];
    int64_t cs[HD / 2], sn[HD / 2];
    word_t kcur[NKV][KV_ROW_WORDS], vcur[NKV][KV_ROW_WORDS];

    rope_cs(pos, cs, sn);
    embed(w0, emb_word, token, h);

layer_loop:
    for (unsigned l = 0; l < NL; l++) {
        const int b = l * 7;
        // ---- attention block
        rmsnorm(w0, norm_word, 2 * l, h, x);
        quant_input(x, D, q);
        gemv(w0, w1, w2, w3, b + 0, q, y, false, tk_id, tk_val);
        for (int i = 0; i < D; i++) qv[i] = y[i];
        gemv(w0, w1, w2, w3, b + 1, q, y, false, tk_id, tk_val);
        for (int i = 0; i < NKV * HD; i++) kvec[i] = y[i];
        gemv(w0, w1, w2, w3, b + 2, q, y, false, tk_id, tk_val);
        for (int i = 0; i < NKV * HD; i++) vvec[i] = y[i];
        rope(qv, NH, cs, sn);
        rope(kvec, NKV, cs, sn);
        word_t skw = 0, svw = 0;
    kvq_loop:
        for (int jj = 0; jj < 2 * NKV; jj++) {
            const int j = jj % NKV;
            const bool isv = jj >= NKV;
            int64_t hv[HD];
            word_t codes[KV_ROW_WORDS];
            for (int i = 0; i < HD; i++) {
#pragma HLS PIPELINE II = 1
                hv[i] = isv ? vvec[j * HD + i] : kvec[j * HD + i];
            }
            int m, e;
            quant_head(hv, codes, m, e);
            for (int t = 0; t < KV_ROW_WORDS; t++) {
                if (isv) vcur[j][t] = codes[t];
                else kcur[j][t] = codes[t];
            }
            if (isv) {
                svw.range(16 * j + 7, 16 * j) = m;
                svw.range(16 * j + 15, 16 * j + 8) = (ap_uint<8>)(ap_int<8>)e;
            } else {
                skw.range(16 * j + 7, 16 * j) = m;
                skw.range(16 * j + 15, 16 * j + 8) = (ap_uint<8>)(ap_int<8>)e;
            }
        }
        attention(kv, l, pos, qv, kcur, vcur, skw, svw, att);
        // store this position's K/V for the following tokens
        for (int j = 0; j < NKV; j++)
            for (int t = 0; t < KV_ROW_WORDS; t++) {
#pragma HLS PIPELINE II = 1
                kv[KV_K_OFF + ((l * NKV + j) * MAXCTX + pos) * KV_ROW_WORDS + t] = kcur[j][t];
                kv[KV_V_OFF + ((l * NKV + j) * MAXCTX + pos) * KV_ROW_WORDS + t] = vcur[j][t];
            }
        kv[KV_SK_OFF + l * MAXCTX + pos] = skw;
        kv[KV_SV_OFF + l * MAXCTX + pos] = svw;

        for (int i = 0; i < D; i++) {
#pragma HLS PIPELINE II = 1
            x[i] = att[i];
        }
        quant_input(x, D, q);
        gemv(w0, w1, w2, w3, b + 3, q, y, false, tk_id, tk_val);
        for (int i = 0; i < D; i++) h[i] = (int32_t)sat32((int64_t)h[i] + y[i]);
        // ---- MLP block
        rmsnorm(w0, norm_word, 2 * l + 1, h, x);
        quant_input(x, D, q);
        gemv(w0, w1, w2, w3, b + 4, q, y, false, tk_id, tk_val);
        gemv(w0, w1, w2, w3, b + 5, q, y2, false, tk_id, tk_val);
        for (int i = 0; i < FF; i++) {
#pragma HLS PIPELINE II = 1
            x[i] = silu_mul1(y[i], y2[i]);
        }
        quant_input(x, FF, q);
        gemv(w0, w1, w2, w3, b + 6, q, y, false, tk_id, tk_val);
        for (int i = 0; i < D; i++) h[i] = (int32_t)sat32((int64_t)h[i] + y[i]);
    }
    rmsnorm(w0, norm_word, 60, h, x);
    quant_input(x, D, q);
    gemv(w0, w1, w2, w3, 210, q, y, true, tk_id, tk_val);
    for (int j = 0; j < 40; j++) {
#pragma HLS PIPELINE II = 1
        word_t o = 0;
        o.range(31, 0) = (ap_uint<32>)tk_id[j];
        o.range(63, 32) = (ap_uint<32>)tk_val[j];
        out[j] = o;
    }
    return 0;
}
