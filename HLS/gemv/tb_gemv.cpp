// Testbench for tinychat_gemv: every GEMV golden vector (INT8 + INT4) must match bit for bit.
// Weights come from the real DDR images written by golden/weight_writer.py.
//   argv[1] == "small"  -> co-simulation subset (skips the 49152-row head and the largest cases)
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "gemv.h"

// software_work/ is found relative to this file (tinyLLM/HLS/gemv/ -> tinyLLM/software_work/);
// override with the environment variable TINYCHAT_SW if needed.
static std::string sw_dir() {
    if (const char *e = getenv("TINYCHAT_SW")) return e;
    std::string f = __FILE__;
    size_t k = f.find_last_of('/');
    return (k == std::string::npos ? std::string(".") : f.substr(0, k)) + "/../../software_work";
}

static std::vector<unsigned char> load(const std::string &p) {
    FILE *f = fopen(p.c_str(), "rb");
    if (!f) { printf("cannot open %s\n", p.c_str()); exit(2); }
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    std::vector<unsigned char> b(n);
    if (fread(b.data(), 1, n, f) != (size_t)n) exit(2);
    fclose(f);
    return b;
}

struct MatInfo { unsigned bits, rows, cols, groups, row_bytes, scale_bytes; size_t data_off; };

static MatInfo mat_info(const std::vector<unsigned char> &img, int idx) {
    uint64_t off_dir, off;
    memcpy(&off_dir, &img[44], 8);
    memcpy(&off, &img[off_dir + 32 * idx + 16], 8);
    if (memcmp(&img[off], "MATX", 4)) { printf("bad matrix header\n"); exit(2); }
    uint32_t f[7];
    memcpy(f, &img[off + 4], 28);
    return {f[1], f[2], f[3], f[4], f[5], f[6], (size_t)off + 64};
}

static int run_case(const std::vector<unsigned char> &img, const std::string &dir, int idx) {
    MatInfo m = mat_info(img, idx);
    auto xc = load(dir + "/x_codes.bin"), xm = load(dir + "/x_m.bin"), xe = load(dir + "/x_e.bin"), yb = load(dir + "/y.bin");
    const int32_t *xm32 = (const int32_t *)xm.data(), *xe32 = (const int32_t *)xe.data(), *yexp = (const int32_t *)yb.data();
    const unsigned G = m.cols / 32, cw = m.cols / 8, sw = (G + 3) / 4;
    // activation buffer
    std::vector<word_t> x(std::max(cw + sw, 216u), 0);         // >= m_axi depth (co-sim copies depth words)
    for (unsigned i = 0; i < cw; i++) {
        word_t v = 0;
        for (int k = 0; k < 8; k++) v.range(8 * k + 7, 8 * k) = (unsigned char)xc[8 * i + k];
        x[i] = v;
    }
    for (unsigned g = 0; g < G; g++) {
        x[cw + g / 4].range(16 * (g % 4) + 7, 16 * (g % 4)) = xm32[g];
        x[cw + g / 4].range(16 * (g % 4) + 15, 16 * (g % 4) + 8) = (unsigned char)(int8_t)xe32[g];
    }
    // weights: copy the rows into word buffers (two halves -> two ports)
    const unsigned rowsA = (m.rows + 1) / 2, rowsB = m.rows - rowsA, wpr = m.row_bytes / 8;
    std::vector<word_t> wA(std::max((size_t)rowsA * wpr, (size_t)160000), 0), wB(std::max((size_t)rowsB * wpr, (size_t)160000), 0);
    for (size_t i = 0; i < (size_t)rowsA * wpr; i++) { uint64_t v; memcpy(&v, &img[m.data_off + 8 * i], 8); wA[i] = v; }
    for (size_t i = 0; i < (size_t)rowsB * wpr; i++) {
        uint64_t v; memcpy(&v, &img[m.data_off + (size_t)rowsA * m.row_bytes + 8 * i], 8); wB[i] = v;
    }
    std::vector<ap_int<32>> yA(std::max(rowsA, 1536u)), yB(std::max(rowsB, 1536u));
    tinychat_gemv(wA.data(), wB.data(), x.data(), x.data(), yA.data(), yB.data(), rowsA, rowsB, m.cols, m.bits);
    int bad = 0;
    for (unsigned r = 0; r < m.rows; r++) {
        int got = r < rowsA ? (int)yA[r] : (int)yB[r - rowsA];
        if (got != yexp[r]) {
            if (bad < 5) printf("   row %u: got %d expected %d\n", r, got, yexp[r]);
            bad++;
        }
    }
    printf("%-40s INT%u %5ux%-5u %s (%d/%u mismatches)\n", dir.substr(dir.rfind("vectors/") + 8).c_str(), m.bits,
           m.rows, m.cols, bad ? "FAIL" : "PASS", bad, m.rows);
    return bad != 0;
}

int main(int argc, char **argv) {
    const bool small = argc > 1 && !strcmp(argv[1], "small");
    const std::string sw = sw_dir(), vd = sw + "/golden/vectors/";
    auto img8 = load(sw + "/golden/out/tinychat_INT8.bin");
    auto img4 = load(sw + "/golden/out/tinychat_M0.bin");
    struct C { const char *dir; int idx; bool int4; bool in_small; };
    const C cases[] = {
        {"gemv/k_192x576", 50, false, true},          {"gemv/q_576x576", 49, false, true},
        {"gemv/q_576x576_stress", 0, false, true},    {"gemv/o_576x576", 52, false, false},
        {"gemv/gate_1536x576", 53, false, false},     {"gemv/down_576x1536", 55, false, true},
        {"gemv/head_49152x576", 210, false, false},
        {"gemv_int4/q_proj_576x576_int4", 0, true, true}, {"gemv_int4/up_proj_1536x576_int4", 75, true, false},
        {"gemv_int4/down_proj_576x1536_int4", 97, true, true},
    };
    int fails = 0, n = 0;
    for (const C &c : cases) {
        if (small && !c.in_small) continue;
        fails += run_case(c.int4 ? img4 : img8, vd + c.dir, c.idx);
        n++;
    }
    printf("\n%d/%d GEMV cases PASS\n", n - fails, n);
    return fails ? 1 : 0;
}
