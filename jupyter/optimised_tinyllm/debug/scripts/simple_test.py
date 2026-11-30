import sys, numpy as np
sys.path.insert(0, "src")
from tinychat2 import BIT, REG, KV_WORDS
from pynq import Overlay, Xlnk
name = sys.argv[1]
ol = Overlay(BIT); ip = ol.tinychat_core_0; xl = Xlnk()
raw = np.fromfile(name + ".bin", np.uint64)
w = xl.cma_array((raw.size,), np.uint64); w[:] = raw
kv = xl.cma_array((KV_WORDS,), np.uint64); kv[:] = 0
out = xl.cma_array((40,), np.uint64)
for k in ("w0", "w1", "w2", "w3"): ip.write(REG[k], w.physical_address)
ip.write(REG["kv"], kv.physical_address); ip.write(REG["out"], out.physical_address)
ip.write(REG["emb_word"], 492992); ip.write(REG["norm_word"], 493138)
ip.write(REG["token"], 1); ip.write(REG["pos"], 0); ip.write(REG["ctrl"], 1)
while not (ip.read(REG["ctrl"]) & 2): pass
np.array(kv).tofile("/tmp/kv_" + name + "_hw.bin")
print("done")
