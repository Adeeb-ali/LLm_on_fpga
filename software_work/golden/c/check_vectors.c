/* Runs every block test vector in golden/vectors through the C golden functions.
 * This is the template for the HLS testbenches: same files, same comparisons.
 * Usage (from software_work/): golden/c/check_vectors golden/out/tinychat_INT8.bin golden/vectors
 */
#define GOLDEN_NO_MAIN
#include "golden.c"

static const char *VD;
static int n_fail = 0, n_case = 0;

static void *rd(const char *blk, const char *cs, const char *name, size_t *n) {
    char p[512];
    snprintf(p, sizeof p, "%s/%s/%s/%s.bin", VD, blk, cs, name);
    return load_file(p, n);
}
static int64_t *rd32(const char *b, const char *c, const char *nm, size_t *n) {
    size_t bytes; int32_t *a = rd(b, c, nm, &bytes); *n = bytes / 4;
    int64_t *o = malloc(*n * 8); for (size_t i = 0; i < *n; i++) o[i] = a[i]; free(a); return o;
}
static void report(const char *b, const char *c, size_t bad, size_t n) {
    n_case++; if (bad) n_fail++;
    printf("%-10s %-28s %s (%zu/%zu mismatches)\n", b, c, bad ? "FAIL" : "PASS", bad, n);
}

static void t_act_quant(const char *c, int g) {
    size_t n, nc, nm; int64_t *x = rd32("act_quant", c, "x", &n);
    int8_t *ec = rd("act_quant", c, "codes", &nc); int64_t *em = rd32("act_quant", c, "m", &nm), *ee = rd32("act_quant", c, "e", &nm);
    int8_t *cc = malloc(n); int32_t *m = malloc(4 * n), *e = malloc(4 * n);
    act_quant(x, (int)n, g, cc, m, e);
    size_t bad = 0; for (size_t i = 0; i < n; i++) bad += cc[i] != ec[i];
    for (size_t i = 0; i < nm; i++) bad += (m[i] != em[i]) + (e[i] != ee[i]);
    report("act_quant", c, bad, n + 2 * nm);
}
static void t_gemv(const char *c, int mi) {
    size_t n, ny; int8_t *xc = rd("gemv", c, "x_codes", &n);
    size_t ng; int64_t *xm64 = rd32("gemv", c, "x_m", &ng), *xe64 = rd32("gemv", c, "x_e", &ng);
    int32_t xm[64], xe[64]; for (size_t i = 0; i < ng; i++) { xm[i] = xm64[i]; xe[i] = xe64[i]; }
    int64_t *ey = rd32("gemv", c, "y", &ny), *y = malloc(8 * ny);
    gemv(&mats[mi], xc, xm, xe, y);
    size_t bad = 0; for (size_t i = 0; i < ny; i++) bad += y[i] != ey[i];
    report("gemv", c, bad, ny);
}
static void t_rmsnorm(const char *c, int ni) {
    size_t n; int64_t *h = rd32("rmsnorm", c, "h", &n), *ex = rd32("rmsnorm", c, "x", &n), x[D];
    rmsnorm(h, norms + ni * D, x);
    size_t bad = 0; for (int i = 0; i < D; i++) bad += x[i] != ex[i];
    report("rmsnorm", c, bad, D);
}
static void t_rope(const char *c, int pos) {
    size_t n; int64_t *x = rd32("rope", c, "x", &n), *ey = rd32("rope", c, "y", &n), cs[32], sn[32];
    int64_t *ec = rd32("rope", c, "cos", &n), *es = rd32("rope", c, "sin", &n);
    rope_cs(pos, cs, sn);
    size_t bad = 0; for (int i = 0; i < 32; i++) bad += (cs[i] != ec[i]) + (sn[i] != es[i]);
    rope(x, NH, cs, sn); for (int i = 0; i < NH * HD; i++) bad += x[i] != ey[i];
    report("rope", c, bad, NH * HD + 64);
}
static void t_silu(const char *c) {
    size_t n; int64_t *g = rd32("silu_mul", c, "g", &n), *u = rd32("silu_mul", c, "u", &n), *a = rd32("silu_mul", c, "a", &n);
    size_t bad = 0; for (size_t i = 0; i < n; i++) bad += silu_mul1(g[i], u[i]) != a[i];
    report("silu_mul", c, bad, n);
}
static void t_exp(void) {
    size_t n; int64_t *d = rd32("exp_neg", "sweep", "d", &n), *p = rd32("exp_neg", "sweep", "p", &n);
    size_t bad = 0; for (size_t i = 0; i < n; i++) bad += exp_neg(d[i]) != p[i];
    report("exp_neg", "sweep", bad, n);
}
static void t_attention(const char *c, int N) {
    size_t n; int64_t *q = rd32("attention", c, "q", &n), *eo = rd32("attention", c, "out", &n);
    int8_t *k = rd("attention", c, "k_codes", &n), *v = rd("attention", c, "v_codes", &n);
    int64_t *k_m = rd32("attention", c, "k_m", &n), *k_e = rd32("attention", c, "k_e", &n);
    int64_t *v_m = rd32("attention", c, "v_m", &n), *v_e = rd32("attention", c, "v_e", &n);
    for (int s = 0; s < N; s++) for (int j = 0; j < NKV; j++) {
        memcpy(kc[0][s][j], k + (s * NKV + j) * HD, HD); memcpy(vc[0][s][j], v + (s * NKV + j) * HD, HD);
        km[0][s][j] = k_m[s * NKV + j]; ke[0][s][j] = k_e[s * NKV + j]; vm[0][s][j] = v_m[s * NKV + j]; ve[0][s][j] = v_e[s * NKV + j];
    }
    n_ctx = N; int64_t out[D];
    attention(0, q, out);
    size_t bad = 0; for (int i = 0; i < D; i++) bad += out[i] != eo[i];
    report("attention", c, bad, D);
}
static void t_topk(const char *c) {
    size_t n; int64_t *lg = rd32("topk", c, "logits", &n), *ei = rd32("topk", c, "ids", &n), *ev = rd32("topk", c, "values", &n);
    int32_t ti[40], tv[40]; topk40(lg, ti, tv);
    size_t bad = 0; for (int i = 0; i < 40; i++) bad += (ti[i] != ei[i]) + (tv[i] != ev[i]);
    report("topk", c, bad, 80);
}
static void t_token(const char *c) {
    size_t n, n2; int64_t *ids = rd32("token", c, "ids", &n), *ei = rd32("token", c, "top40_ids", &n2), *ev = rd32("token", c, "top40_values", &n2);
    n_ctx = 0; static int64_t lg[VOCAB]; size_t bad = 0;
    for (size_t t = 0; t < n; t++) {
        forward((int)ids[t], lg); int32_t ti[40], tv[40]; topk40(lg, ti, tv);
        for (int i = 0; i < 40; i++) bad += (ti[i] != ei[t * 40 + i]) + (tv[i] != ev[t * 40 + i]);
    }
    report("token", c, bad, n2 * 2);
}

int main(int argc, char **argv) {
    load_weights(argv[1]); VD = argv[2];
    t_act_quant("real_576_g32", 32); t_act_quant("real_1536_g32", 32); t_act_quant("synthetic_576_g32", 32); t_act_quant("real_k_g64", 64);
    t_gemv("q_576x576", 7 * 7 + 0); t_gemv("k_192x576", 7 * 7 + 1); t_gemv("o_576x576", 7 * 7 + 3);
    t_gemv("gate_1536x576", 7 * 7 + 4); t_gemv("down_576x1536", 7 * 7 + 6); t_gemv("head_49152x576", 210); t_gemv("q_576x576_stress", 0);
    t_rmsnorm("embed_L00_input", 0); t_rmsnorm("final_hidden_final_norm", 60); t_rmsnorm("synthetic_massive_L10_post", 21); t_rmsnorm("synthetic_tiny_L03_input", 6);
    int P[] = {0, 1, 63, 1023, 4095, 8191}; char b[32];
    for (int i = 0; i < 6; i++) { snprintf(b, 32, "pos_%d", P[i]); t_rope(b, P[i]); }
    t_silu("real_L00"); t_silu("sweep_-20_20"); t_exp();
    t_attention("ctx_1", 1); t_attention("ctx_64", 64); t_attention("ctx_512", 512); t_attention("ctx_1024", 1024);
    t_topk("real"); t_topk("ties"); t_token("chat_capital_of_japan");
    printf("\n%d/%d cases PASS\n", n_case - n_fail, n_case);
    return n_fail != 0;
}
