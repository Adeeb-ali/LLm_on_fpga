"""TinyChat-Z2 v2 hardware test (run as root:  sudo python3 test_v2.py [fclk_mhz]).

1. Whole token on the FPGA vs golden top-40 (bit-exact), 61 positions
2. Speed at short and long context
3. Chat answers (with system-prompt reuse)
Writes results/test_v2.json
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "src"))
from tinychat2 import TinyChat2  # noqa: E402

fclk = float(sys.argv[1]) if len(sys.argv) > 1 else None
tc = TinyChat2(fclk_mhz=fclk) if fclk else TinyChat2()
R = {"fclk_mhz": tc.fclk}

print("\n== 1. Whole token on the FPGA vs golden")
d = os.path.join(HERE, "vectors", "token", "chat_capital_of_japan")
ids = np.fromfile(d + "/ids.bin", np.int32)
ti = np.fromfile(d + "/top40_ids.bin", np.int32).reshape(-1, 40)
tv = np.fromfile(d + "/top40_values.bin", np.int32).reshape(-1, 40)
bad = 0
t0 = time.time()
for p, t in enumerate(ids):
    gi, gv = tc.step(t, p)
    bad += not (np.array_equal(gi, ti[p]) and np.array_equal(gv, tv[p]))
dt = (time.time() - t0) / len(ids)
print("  %d positions, %d differ -> %s  (%.1f ms/token, %.2f tok/s)" % (len(ids), bad, "BIT-EXACT" if bad == 0 else "MISMATCH",
                                                                    1e3 * dt, 1 / dt))
R["token_check"] = {"positions": len(ids), "differing": bad, "ms_per_token": 1e3 * dt}
tc.cached = []

print("\n== 2. Speed vs context length")
R["speed"] = []
for ctx in (16, 256, 512, 1000):
    t0 = time.time()
    n = 8
    for k in range(n):
        tc.step(100 + k, ctx + k)
    dt = (time.time() - t0) / n
    print("  context %4d: %.1f ms/token = %.2f tok/s" % (ctx, 1e3 * dt, 1 / dt))
    R["speed"].append({"context": ctx, "ms_per_token": 1e3 * dt, "tok_per_s": 1 / dt})
tc.cached = []

print("\n== 3. Chat")
R["chat"] = []
for q in ("What is the capital of Japan?", "Write a Python function that adds two numbers.", "How can I improve my sleep?"):
    print("\nUSER: " + q + "\nTINYCHAT: ", end="")
    a = tc.chat(q, max_new_tokens=256)
    R["chat"].append({"q": q, "a": a, "timing": tc.last_timing})

os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
with open(os.path.join(HERE, "results", "test_v2.json"), "w") as f:
    json.dump(R, f, indent=1, default=float)
print("\nsaved results/test_v2.json")
