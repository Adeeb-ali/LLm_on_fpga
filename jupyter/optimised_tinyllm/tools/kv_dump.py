"""Layer-check helper: run a token sequence on the FPGA and save the whole KV cache and every top-40.

    cd /home/xilinx/jupyter_notebooks/optimised_tinyllm
    sudo python3 tools/kv_dump.py [ids.bin]          (default: the 61-token golden chat sequence)

Writes /tmp/kv_seq_hw.bin (KV cache, all 30 layers) and /tmp/top_seq_hw.bin (top-40 of every position).
Compare them on the PC with the C model's dump of the same sequence, word by word, layer by layer.
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from tinychat2 import TinyChat2  # noqa: E402

ids_file = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "vectors", "token", "chat_capital_of_japan", "ids.bin")
ids = np.fromfile(ids_file, np.int32)
tc = TinyChat2()
tc.kv[:] = 0
tops = []
for p, t in enumerate(ids):
    tc.step(int(t), p)
    tops.append(np.array(tc.out, dtype=np.uint64))
np.array(tc.kv, dtype=np.uint64).tofile("/tmp/kv_seq_hw.bin")
np.concatenate(tops).tofile("/tmp/top_seq_hw.bin")
print("done: %d positions -> /tmp/kv_seq_hw.bin, /tmp/top_seq_hw.bin" % len(ids))
