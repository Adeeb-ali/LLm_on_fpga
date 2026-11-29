/* TinyChat-Z2 ARM library (v1 "first light"): the bit-exact golden model runs on the Cortex-A9,
 * and every matrix-vector product is sent to the tinychat_gemv IP on the FPGA.
 *
 * Built on the board:  make   (-> libtinychat.so, loaded from Python with ctypes)
 * Needs root (mmap of /dev/mem for the IP registers); PYNQ notebooks run as root.
 */
#define GOLDEN_NO_MAIN
#include "golden.c"

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

/* register map (HLS/gemv/.../xtinychat_gemv_hw.h) */
#define R_CTRL 0x00
#define R_WA 0x10
#define R_WB 0x1c
#define R_XA 0x28
#define R_XB 0x34
#define R_YA 0x40
#define R_YB 0x4c
#define R_ROWSA 0x58
#define R_ROWSB 0x60
#define R_COLS 0x68
#define R_BITS 0x70

static volatile uint32_t *regs;
static const uint8_t *w_virt;  /* weight image (CMA) */
static uint32_t w_phys;
static uint8_t *x_virt;        /* activation buffer (CMA, uncached) */
static uint32_t x_phys;
static volatile int32_t *y_virt; /* output buffer (CMA, uncached) */
static uint32_t y_phys;
static double t_fpga, t_total;
static long n_calls;
static int use_fpga = 1;

static inline double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}
static inline void wr(int off, uint32_t v) { regs[off / 4] = v; }

static void fpga_gemv(int mat, const int8_t *xc, const int32_t *xm, const int32_t *xe, int64_t *y) {
    const Mat *W = &mats[mat];
    const unsigned G = W->groups, rowsA = (W->rows + 1) / 2, rowsB = W->rows - rowsA;
    const uint32_t wp = w_phys + (uint32_t)(W->data - w_virt);
    double t0 = now();
    memcpy(x_virt, xc, W->cols);                        /* codes */
    uint16_t sc[64];
    for (unsigned g = 0; g < G; g++) sc[g] = (uint16_t)((xm[g] & 0xFF) | ((xe[g] & 0xFF) << 8));
    memcpy(x_virt + W->cols, sc, 2 * G);                /* scales */
    __asm__ volatile("dsb" ::: "memory");
    wr(R_WA, wp); wr(R_WB, wp + rowsA * W->row_bytes);
    wr(R_XA, x_phys); wr(R_XB, x_phys);
    wr(R_YA, y_phys); wr(R_YB, y_phys + 4 * rowsA);
    wr(R_ROWSA, rowsA); wr(R_ROWSB, rowsB); wr(R_COLS, W->cols); wr(R_BITS, W->bits);
    wr(R_CTRL, 1);                                      /* ap_start */
    while (!(regs[R_CTRL / 4] & 0x2)) { }               /* ap_done */
    __asm__ volatile("dsb" ::: "memory");
    for (unsigned r = 0; r < W->rows; r++) y[r] = y_virt[r];
    t_fpga += now() - t0;
    n_calls++;
}

/* ---------------------------------------------------------------- API (ctypes) */
int tc_init(void *wv, uint32_t wp, void *xv, uint32_t xp, void *yv, uint32_t yp, uint32_t ip_base) {
    w_virt = wv; w_phys = wp; x_virt = xv; x_phys = xp; y_virt = yv; y_phys = yp;
    if (memcmp(w_virt, "TCZ2WGT1", 8)) return -1;
    load_weights_mem(w_virt);
    int fd = open("/dev/mem", O_RDWR | O_SYNC);
    if (fd < 0) return -2;
    void *m = mmap(0, 0x10000, PROT_READ | PROT_WRITE, MAP_SHARED, fd, ip_base);
    close(fd);
    if (m == MAP_FAILED) return -3;
    regs = m;
    gemv_hook = fpga_gemv;
    return (int)(regs[0] & 0xF);   /* 4 = idle */
}

void tc_set_fpga(int on) { use_fpga = on; gemv_hook = on ? fpga_gemv : 0; }
void tc_reset(void) { n_ctx = 0; t_fpga = t_total = 0; n_calls = 0; }
int tc_position(void) { return n_ctx; }

/* one token: returns the top-1 id; fills top40 ids/values (V-format logits) */
int tc_step(int id, int32_t *top_ids, int32_t *top_vals) {
    static int64_t logits[VOCAB];
    int32_t ti[40], tv[40];
    if (n_ctx >= MAXCTX) return -1;
    double t0 = now();
    forward(id, logits);
    topk40(logits, ti, tv);
    t_total += now() - t0;
    if (top_ids) memcpy(top_ids, ti, sizeof ti);
    if (top_vals) memcpy(top_vals, tv, sizeof tv);
    return ti[0];
}

/* one matrix-vector product (for the block tests) */
void tc_gemv(int mat, const int8_t *xc, const int32_t *xm, const int32_t *xe, int32_t *y) {
    static int64_t y64[VOCAB];
    if (use_fpga) fpga_gemv(mat, xc, xm, xe, y64);
    else gemv(&mats[mat], xc, xm, xe, y64);
    for (unsigned r = 0; r < mats[mat].rows; r++) y[r] = (int32_t)y64[r];
}

/* timing: [total s, fpga s, fpga calls] since tc_reset */
void tc_stats(double *out) { out[0] = t_total; out[1] = t_fpga; out[2] = (double)n_calls; }
