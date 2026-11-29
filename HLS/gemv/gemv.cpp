// TinyChat-Z2 GEMV engine -- see gemv.h. One 64-bit beat per clock per port (II=1), long AXI bursts.
#include "gemv.h"
#include <hls_stream.h>

typedef ap_uint<128> xword_t;  // 16 activation codes

// rsr(x, s): round-half-up shift right by s (s <= 0: shift left), shift clamped to 62
static ap_int<64> rsr64(ap_int<64> x, int s) {
#pragma HLS INLINE
    if (s > 0) {
        if (s > 62) s = 62;
        ap_int<64> half = ap_int<64>(1) << (s - 1);
        return (x + half) >> s;
    }
    return x << (-s);
}

static ap_int<32> sat32(ap_int<64> x) {
#pragma HLS INLINE
    const ap_int<64> hi = 2147483647, lo = -2147483648LL;
    return x > hi ? ap_int<32>(hi) : (x < lo ? ap_int<32>(lo) : ap_int<32>(x));
}

// a * b for a small b, by shift-and-add: one adder, 8 clocks, once per matrix (no DSP, no wide multiplier)
static unsigned mul_small(unsigned a, unsigned b) {
    unsigned r = 0;
mul_small_loop:
    for (int k = 0; k < 8; k++) {
#pragma HLS PIPELINE off
        if ((b >> k) & 1) r += a << k;
    }
    return r;
}

// load the activation codes (16 per entry) and the group scales into local memory
static void load_x(const word_t *x, unsigned cols, xword_t xw[MAX_COLS / 16], ap_uint<8> xm[MAX_G],
                   ap_int<8> xe[MAX_G]) {
    const unsigned cw = cols / 8, G = cols / 32, sw = (G + 3) / 4;
    word_t lo = 0;
load_x_loop:
    for (unsigned i = 0; i < cw + sw; i++) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = 77 max = 204
        word_t v = x[i];
        if (i < cw) {
            if (i & 1) xw[i >> 1] = (xword_t(v) << 64) | xword_t(lo);
            else lo = v;
        } else {
            unsigned g0 = (i - cw) * 4;
            for (int k = 0; k < 4; k++) {
#pragma HLS UNROLL
                if (g0 + k < G) {
                    xm[g0 + k] = v.range(16 * k + 7, 16 * k);
                    xe[g0 + k] = v.range(16 * k + 15, 16 * k + 8);
                }
            }
        }
    }
}

// one entry per group of 32 weights: integer group sum + everything stage 2 needs
struct grp_t {
    ap_int<24> S;      // sum of 32 weight*activation products
    ap_uint<16> sw;    // weight scale (bf16)
    ap_uint<8> xm;     // activation scale mantissa
    ap_int<8> xe;      // activation scale exponent
    bool last;         // last group of the row
};

// stage 1: read one 64-bit beat per clock, multiply-add, emit one grp_t per finished group
static void mac_stage(const word_t *w, unsigned rows, unsigned cols, unsigned bits,
                      const xword_t xw[MAX_COLS / 16], const ap_uint<8> xm[MAX_G], const ap_int<8> xe[MAX_G],
                      hls::stream<grp_t> &out) {
    const bool b8 = bits == 8;
    const unsigned G = cols / 32;
    const unsigned sb = (G + 3) / 4;                    // scale beats per row (4 bf16 per beat)
    const unsigned bpr = sb + (b8 ? cols / 8 : cols / 16);
    const unsigned total = mul_small(rows, bpr);         // beats per row <= 204 (8 bits)

    ap_uint<16> sc[2][MAX_G];                           // row scales, double-buffered by row parity
#pragma HLS ARRAY_PARTITION variable = sc type = cyclic factor = 4 dim = 2

    unsigned b = 0;
    ap_uint<1> p = 0;
    ap_int<24> S = 0;
beat_loop:
    for (unsigned i = 0; i < total; i++) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = 14784 max = 3784704
#pragma HLS DEPENDENCE variable = sc type = inter false
        word_t v = w[i];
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
                    ap_int<16> pr = wk * xk;                 // INT8 x INT8: one DSP48 each
#pragma HLS BIND_OP variable = pr op = mul impl = dsp
                    part += pr;
                }
            } else {
                for (int k = 0; k < 16; k++) {
#pragma HLS UNROLL
                    ap_int<4> wk = v.range(4 * k + 3, 4 * k);
                    ap_int<8> xk = xv.range(8 * k + 7, 8 * k);
                    ap_int<12> pr = wk * xk;                 // INT4 x INT8: small LUT multiplier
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

// stage 2: scale, round, accumulate (one group per clock at most), write y at the end of each row
static void acc_stage(hls::stream<grp_t> &in, ap_int<32> *y, unsigned rows, unsigned cols) {
    const unsigned n = mul_small(rows, cols / 32);       // groups per row <= 48
    ap_int<64> acc = 0;
    unsigned r = 0;
acc_loop:
    for (unsigned i = 0; i < n; i++) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = 3456 max = 884736
        grp_t e = in.read();
        const ap_uint<8> mw = e.sw.range(6, 0) | 0x80;
        const int Ew = e.sw.range(14, 7);
        ap_uint<16> ms = mw * e.xm;                      // 8x8 scale product in LUTs
#pragma HLS BIND_OP variable = ms op = mul impl = fabric latency = 1
        const ap_int<40> t = ap_int<40>(e.S) * ms;       // 24x16: exactly one DSP48 (same integer as S*mw*xm)
        const ap_int<64> term = rsr64(t, 126 - Ew - int(e.xe));
        const ap_int<64> acc_n = acc + term;
        if (e.last) {
            y[r++] = sat32(rsr64(acc_n, 8));   // F_A - F_V = 8
            acc = 0;
        } else {
            acc = acc_n;
        }
    }
}

static void gemv_core(const word_t *w, ap_int<32> *y, unsigned rows, unsigned cols, unsigned bits,
                      const xword_t xw[MAX_COLS / 16], const ap_uint<8> xm[MAX_G], const ap_int<8> xe[MAX_G]) {
#pragma HLS DATAFLOW
    hls::stream<grp_t, 16> grp;
    mac_stage(w, rows, cols, bits, xw, xm, xe, grp);
    acc_stage(grp, y, rows, cols);
}

static void gemv_half(const word_t *w, const word_t *x, ap_int<32> *y, unsigned rows, unsigned cols, unsigned bits) {
    xword_t xw[MAX_COLS / 16];
    ap_uint<8> xm[MAX_G];
    ap_int<8> xe[MAX_G];
    if (rows == 0) return;
    load_x(x, cols, xw, xm, xe);
    gemv_core(w, y, rows, cols, bits, xw, xm, xe);
}

void tinychat_gemv(const word_t *wA, const word_t *wB, const word_t *xA, const word_t *xB,
                   ap_int<32> *yA, ap_int<32> *yB,
                   unsigned rowsA, unsigned rowsB, unsigned cols, unsigned bits) {
#pragma HLS INTERFACE mode = m_axi port = wA bundle = gmem0 offset = slave depth = 160000 max_read_burst_length = 256 num_read_outstanding = 8 latency = 64
#pragma HLS INTERFACE mode = m_axi port = xA bundle = gmem0 offset = slave depth = 216
#pragma HLS INTERFACE mode = m_axi port = yA bundle = gmem0 offset = slave depth = 1536 max_write_burst_length = 2 num_write_outstanding = 4
#pragma HLS INTERFACE mode = m_axi port = wB bundle = gmem1 offset = slave depth = 160000 max_read_burst_length = 256 num_read_outstanding = 8 latency = 64
#pragma HLS INTERFACE mode = m_axi port = xB bundle = gmem1 offset = slave depth = 216
#pragma HLS INTERFACE mode = m_axi port = yB bundle = gmem1 offset = slave depth = 1536 max_write_burst_length = 2 num_write_outstanding = 4
#pragma HLS INTERFACE mode = s_axilite port = wA bundle = control
#pragma HLS INTERFACE mode = s_axilite port = wB bundle = control
#pragma HLS INTERFACE mode = s_axilite port = xA bundle = control
#pragma HLS INTERFACE mode = s_axilite port = xB bundle = control
#pragma HLS INTERFACE mode = s_axilite port = yA bundle = control
#pragma HLS INTERFACE mode = s_axilite port = yB bundle = control
#pragma HLS INTERFACE mode = s_axilite port = rowsA bundle = control
#pragma HLS INTERFACE mode = s_axilite port = rowsB bundle = control
#pragma HLS INTERFACE mode = s_axilite port = cols bundle = control
#pragma HLS INTERFACE mode = s_axilite port = bits bundle = control
#pragma HLS INTERFACE mode = s_axilite port = return bundle = control
#pragma HLS DATAFLOW
    gemv_half(wA, xA, yA, rowsA, cols, bits);
    gemv_half(wB, xB, yB, rowsB, cols, bits);
}
