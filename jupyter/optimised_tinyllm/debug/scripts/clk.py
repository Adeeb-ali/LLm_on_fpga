import sys, numpy as np
sys.path.insert(0, "src")
from tinychat2 import TinyChat2
from pynq import Clocks
d = "vectors/token/chat_capital_of_japan/"
ti = np.fromfile(d+"top40_ids.bin", np.int32).reshape(-1,40)
tc = TinyChat2(verbose=False)
for f in (142.86, 100, 50):
    Clocks.fclk0_mhz = f
    tc.kv[:] = 0
    gi, gv = tc.step(1, 0)
    print("fclk %.1f  top5 %s gold %s K0 %016x" % (Clocks.fclk0_mhz, list(gi[:5]), list(ti[0][:5]), int(tc.kv[0])))
