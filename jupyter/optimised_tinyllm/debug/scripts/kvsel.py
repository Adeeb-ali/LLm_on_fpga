import sys, numpy as np
sys.path.insert(0, "src")
from tinychat2 import TinyChat2
from patchv import patch
tc = TinyChat2(verbose=False)
mv = memoryview(tc.w)
print(patch(mv, col0=0)); tc.w.flush()
tc.kv[:] = 0
tc.step(1, 0)
np.array(tc.kv).tofile("/tmp/kv_sel0_hw.bin")
