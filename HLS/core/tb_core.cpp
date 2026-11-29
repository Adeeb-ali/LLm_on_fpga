// Testbench for tinychat_core: feeds the golden token vector (prompt + generated tokens) one token per call,
// with the real DDR weight image and a KV cache in memory, and compares every top-40 bit for bit.
//   argv[1] = number of positions to test (default: all); TINYCHAT_SW overrides the software_work path
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "core.h"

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

int main(int argc, char **argv) {
    const std::string sw = sw_dir();
    auto img = load(sw + "/golden/out/tinychat_INT8.bin");
    const std::string vd = sw + "/golden/vectors/token/chat_capital_of_japan/";
    auto idsb = load(vd + "ids.bin"), tib = load(vd + "top40_ids.bin"), tvb = load(vd + "top40_values.bin");
    const int32_t *ids = (const int32_t *)idsb.data(), *ti = (const int32_t *)tib.data(), *tv = (const int32_t *)tvb.data();
    int npos = (int)(idsb.size() / 4);
    if (argc > 1 && atoi(argv[1]) > 0 && atoi(argv[1]) < npos) npos = atoi(argv[1]);

    std::vector<word_t> w((img.size() + 7) / 8);
    for (size_t i = 0; i < w.size(); i++) {
        uint64_t v = 0;
        memcpy(&v, &img[8 * i], std::min<size_t>(8, img.size() - 8 * i));
        w[i] = v;
    }
    uint64_t off_emb, off_norm;
    memcpy(&off_emb, &img[52], 8);
    memcpy(&off_norm, &img[60], 8);
    std::vector<word_t> kv(KV_WORDS, 0), out(40, 0);

    int bad = 0;
    for (int p = 0; p < npos; p++) {
        int r = tinychat_core(w.data(), w.data(), w.data(), w.data(), kv.data(), out.data(), ids[p], p,
                              (unsigned)(off_emb / 8), (unsigned)(off_norm / 8));
        int diff = r != 0;
        for (int j = 0; j < 40; j++) {
            int32_t gid = (int32_t)out[j].range(31, 0), gv = (int32_t)out[j].range(63, 32);
            if (gid != ti[p * 40 + j] || gv != tv[p * 40 + j]) diff++;
        }
        printf("pos %2d token %5d -> top1 %5d (golden %5d) %s\n", p, ids[p], (int)out[0].range(31, 0), ti[p * 40],
               diff ? "MISMATCH" : "ok");
        fflush(stdout);
        bad += diff != 0;
    }
    printf("\n%d/%d positions bit-exact\n", npos - bad, npos);
    return bad ? 1 : 0;
}
