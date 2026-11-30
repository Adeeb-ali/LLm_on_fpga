import sys, struct, numpy as np
sys.path.insert(0, "src")
from tinychat2 import TinyChat2, REG
tc = TinyChat2(verbose=False)
d = "vectors/token/chat_capital_of_japan/"
ti = np.fromfile(d+"top40_ids.bin", np.int32).reshape(-1,40)
hdr = bytes(tc.w[:128]); oe, on = struct.unpack_from("<QQ", hdr, 52)
w64 = np.frombuffer(memoryview(tc.w), dtype=np.uint64)
NBW = 61 * 576 // 2
B = 800                                  # word offset inside the KV buffer (l=0 rows at s>=100, unused at pos 0)
def fill():
    tc.kv[:] = 0
    tc.kv[B + 73: B + 146] = w64[oe // 8 + 73: oe // 8 + 146]
    tc.kv[B + 147: B + 147 + NBW] = w64[on // 8: on // 8 + NBW]
def run(label):
    gi, gv = tc.step(1, 0)
    print("%-22s top5 %s gold %s K0 %016x" % (label, list(gi[:5]), list(ti[0][:5]), int(tc.kv[0])))
tc.kv[:] = 0; run("original")
delta = tc.kv.physical_address - tc.w.physical_address
print("delta bytes", delta)
fill(); tc.ip.write(REG["emb_word"], delta // 8 + B); tc.ip.write(REG["norm_word"], on // 8); run("emb relocated")
fill(); tc.ip.write(REG["emb_word"], oe // 8); tc.ip.write(REG["norm_word"], delta // 8 + B + 147); run("norm relocated")
fill(); tc.ip.write(REG["emb_word"], delta // 8 + B); tc.ip.write(REG["norm_word"], delta // 8 + B + 147); run("both relocated")
