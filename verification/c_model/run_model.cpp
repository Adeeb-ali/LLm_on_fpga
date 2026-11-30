// C model of the core over a token sequence; checks top-40 against golden_dir if given.
// run_model <weights.bin> <ids.bin> <kv_out.bin> <top_out.bin> [golden_dir] [n]
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "core.h"

static std::vector<unsigned char> load(const char *p) {
    FILE *f = fopen(p, "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", p); exit(2); }
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    std::vector<unsigned char> b(n);
    if (fread(b.data(), 1, n, f) != (size_t)n) { fprintf(stderr, "read error %s\n", p); exit(2); }
    fclose(f);
    return b;
}

int main(int argc, char **argv) {
    if (argc < 5) {
        fprintf(stderr, "usage: %s weights.bin ids.bin kv_out.bin top_out.bin [golden_dir] [n]\n", argv[0]);
        return 2;
    }
    std::vector<unsigned char> img = load(argv[1]);
    std::vector<word_t> w((img.size() + 7) / 8);
    for (size_t i = 0; i < w.size(); i++) {
        uint64_t v = 0;
        memcpy(&v, &img[8 * i], std::min<size_t>(8, img.size() - 8 * i));
        w[i] = v;
    }
    uint64_t off_emb, off_norm;
    memcpy(&off_emb, &img[52], 8);
    memcpy(&off_norm, &img[60], 8);

    std::vector<unsigned char> ib = load(argv[2]);
    std::vector<int32_t> ids(ib.size() / 4);
    memcpy(ids.data(), ib.data(), ids.size() * 4);
    size_t n = ids.size();
    if (argc > 6) n = std::min<size_t>(n, atoi(argv[6]));

    std::vector<unsigned char> gi, gv;
    const bool check = argc > 5 && strlen(argv[5]) > 0;
    if (check) {
        gi = load((std::string(argv[5]) + "/top40_ids.bin").c_str());
        gv = load((std::string(argv[5]) + "/top40_values.bin").c_str());
        n = std::min(n, gi.size() / 160);
    }

    std::vector<word_t> kv(KV_WORDS, 0), out(40, 0);
    FILE *ft = fopen(argv[4], "wb");
    int bad = 0;
    for (size_t p = 0; p < n; p++) {
        tinychat_core(w.data(), w.data(), w.data(), w.data(), kv.data(), out.data(), ids[p], p, off_emb / 8,
                      off_norm / 8);
        bool ok = true;
        for (int j = 0; j < 40; j++) {
            uint64_t v = out[j].to_uint64();
            fwrite(&v, 8, 1, ft);
            if (check) {
                uint32_t id, val;
                memcpy(&id, &gi[160 * p + 4 * j], 4);
                memcpy(&val, &gv[160 * p + 4 * j], 4);
                ok &= (uint32_t)v == id && (uint32_t)(v >> 32) == val;
            }
        }
        bad += !ok;
        printf("pos %3zu token %6d -> top1 %6d%s\n", p, ids[p], (int)out[0].range(31, 0),
               check ? (ok ? "  ok" : "  MISMATCH") : "");
    }
    fclose(ft);
    FILE *fk = fopen(argv[3], "wb");
    for (auto &x : kv) {
        uint64_t v = x.to_uint64();
        fwrite(&v, 8, 1, fk);
    }
    fclose(fk);
    if (check) printf("\n%zu/%zu positions bit-exact vs golden -> %s\n", n - bad, n, bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}
