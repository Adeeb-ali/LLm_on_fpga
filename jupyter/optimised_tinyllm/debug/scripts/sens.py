import sys, struct, numpy as np
sys.path.insert(0, "src")
from tinychat2 import TinyChat2, REG
tc = TinyChat2(verbose=False)
hdr = bytes(tc.w[:128]); oe, on = struct.unpack_from("<QQ", hdr, 52)
def k0(tok, pos, label):
    tc.kv[:] = 0
    gi, _ = tc.step(tok, pos)
    i = ((0 * 3 + 0) * 1024 + pos) * 8
    print("%-26s K0 %016x  top3 %s  ret %d" % (label, int(tc.kv[i]), list(gi[:3]), tc.ip.read(REG["ret"])))
k0(1, 0, "token 1 pos 0")
k0(2, 0, "token 2 pos 0")
k0(64, 0, "token 64 pos 0")
k0(1, 5, "token 1 pos 5")
tc.ip.write(REG["emb_word"], oe // 8 + 73 * 100); k0(1, 0, "emb_word +100 rows")
tc.ip.write(REG["emb_word"], oe // 8)
tc.ip.write(REG["norm_word"], 0); k0(1, 0, "norm_word = 0")
tc.ip.write(REG["norm_word"], on // 8)
print("readback emb %x norm %x token %d pos %d" % (tc.ip.read(REG["emb_word"]), tc.ip.read(REG["norm_word"]), tc.ip.read(REG["token"]), tc.ip.read(REG["pos"])))
