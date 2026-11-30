import sys, numpy as np
sys.path.insert(0, "src")
from tinychat2 import TinyChat2
tc = TinyChat2(verbose=False)
tc.kv[:] = 0
tc.step(1, 0)
np.array(tc.kv).tofile("/tmp/kv_hw.bin")
print("ok")
