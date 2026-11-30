import sys, struct, numpy as np
sys.path.insert(0, "src")
from tinychat2 import TinyChat2, REG
from pynq import Xlnk
tc = TinyChat2(verbose=False)
d = "vectors/token/chat_capital_of_japan/"
ti = np.fromfile(d+"top40_ids.bin", np.int32).reshape(-1,40)
hdr = bytes(tc.w[:128]); oe, on = struct.unpack_from("<QQ", hdr, 52)
def run(label):
    tc.kv[:] = 0
    gi, gv = tc.step(1, 0)
    k0 = int(tc.kv[0])
    print("%-28s top5 %s  gold %s  K0 %016x" % (label, list(gi[:5]), list(ti[0][:5]), k0))
run("original")
# copy emb table + norms into a new buffer above w
NB = 61 * 576 * 4
b = Xlnk().cma_array((2 * 584 + 8 + NB,), np.uint8)
b[:] = 0
b[584:1168] = tc.w[oe + 584: oe + 1168]
b[1176:1176 + NB] = tc.w[on: on + NB]
delta = b.physical_address - tc.w.physical_address
print("w phys %x  copy phys %x  delta %d" % (tc.w.physical_address, b.physical_address, delta))
if delta > 0 and delta % 8 == 0:
    tc.ip.write(REG["emb_word"], (delta) // 8)
    tc.ip.write(REG["norm_word"], (delta + 1176) // 8)
    run("emb+norm relocated")
    tc.ip.write(REG["emb_word"], oe // 8); tc.ip.write(REG["norm_word"], on // 8)
# read path: what does the FPGA see if we read embedding through the ARM? compare words
w64 = np.frombuffer(memoryview(tc.w), dtype=np.uint64)
print("emb row1 word0 %016x  norm word0 %016x" % (int(w64[oe//8 + 73]), int(w64[on//8])))
run("original again")
