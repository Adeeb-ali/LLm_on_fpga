"""Compare two KV-cache dumps layer by layer.

    python3 compare_kv.py <kv_a.bin> <kv_b.bin> <n_positions> [top_a.bin top_b.bin]
"""
import struct
import sys

NL, NKV, MAXCTX, ROWW = 30, 3, 1024, 8
V_OFF = NL * NKV * MAXCTX * ROWW
SK_OFF = 2 * V_OFF
SV_OFF = SK_OFF + NL * MAXCTX


def main():
    a = open(sys.argv[1], "rb").read()
    b = open(sys.argv[2], "rb").read()
    n = int(sys.argv[3])
    w = lambda d, i: struct.unpack_from("<Q", d, 8 * i)[0]
    total = compared = 0
    first = None
    for layer in range(NL):
        bad = []
        for p in range(n):
            idx = [base + ((layer * NKV + j) * MAXCTX + p) * ROWW + t
                   for base in (0, V_OFF) for j in range(NKV) for t in range(ROWW)]
            idx += [SK_OFF + layer * MAXCTX + p, SV_OFF + layer * MAXCTX + p]
            e = sum(w(a, i) != w(b, i) for i in idx)
            compared += len(idx)
            total += e
            if e:
                bad.append(p)
        if bad and first is None:
            first = (layer, bad[0])
        print("layer %2d: %s" % (layer, "all %d positions exact" % n if not bad
                                 else "%d positions differ, first at position %d" % (len(bad), bad[0])))
    print("KV words compared: %d, differing: %d%s" % (compared, total,
                                                       "" if first is None else ", first error at layer %d position %d" % first))
    ok = total == 0
    if len(sys.argv) > 5:
        ta, tb = open(sys.argv[4], "rb").read(), open(sys.argv[5], "rb").read()
        same = ta == tb
        print("top-40 of %d positions: %s" % (len(ta) // 320, "identical" if same else "DIFFERENT"))
        ok &= same
    print("RESULT:", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
