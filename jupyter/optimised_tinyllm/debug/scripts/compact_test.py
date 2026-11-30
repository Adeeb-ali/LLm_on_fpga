import sys, numpy as np
sys.path.insert(0, "src")
from tinychat2 import BIT, REG, KV_WORDS
from pynq import Overlay, Xlnk, Clocks
ol = Overlay(BIT); Clocks.fclk0_mhz = 100
ip = ol.tinychat_core_0
xl = Xlnk()
raw = np.fromfile("compact.bin", np.uint64)
for cache in (0, 1):
    w = xl.cma_array((raw.size,), np.uint64, cacheable=cache)
    w[:] = raw
    if cache: w.flush()
    kv = xl.cma_array((KV_WORDS,), np.uint64); kv[:] = 0
    out = xl.cma_array((40,), np.uint64)
    for k in ("w0", "w1", "w2", "w3"): ip.write(REG[k], w.physical_address)
    ip.write(REG["kv"], kv.physical_address); ip.write(REG["out"], out.physical_address)
    ip.write(REG["emb_word"], 492960); ip.write(REG["norm_word"], 493106)
    ip.write(REG["token"], 1); ip.write(REG["pos"], 0); ip.write(REG["ctrl"], 1)
    while not (ip.read(REG["ctrl"]) & 2): pass
    print("cacheable=%d w phys %x  K0 %016x  (expected 291fbf4ad6e90882)" % (cache, w.physical_address, int(kv[0])))
    w.freebuffer(); kv.freebuffer(); out.freebuffer()
