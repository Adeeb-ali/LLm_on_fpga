"""TinyChat-Z2 full hardware test on the PYNQ-Z2 (run as root:  sudo python3 test_hw.py).

1. GEMV IP vs golden vectors (all INT8 shapes, bit-exact)
2. Whole model, token by token (FPGA GEMV + ARM) vs golden top-40 (bit-exact)
3. Speed: FPGA vs ARM-only
4. Chat answers
Writes results/test_hw.json
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "src"))
from tinychat import TinyChat  # noqa: E402

V = os.path.join(HERE, "vectors")
R = {}


def rd(path, dt):
    return np.fromfile(path, dt)


tc = TinyChat()
bytes_per_token = 143647936

# ------------------------------------------------------------------ 1. GEMV vectors
print("\n== 1. GEMV IP vs golden vectors")
cases = [("q_576x576", 49), ("k_192x576", 50), ("o_576x576", 52), ("gate_1536x576", 53), ("down_576x1536", 55),
         ("head_49152x576", 210), ("q_576x576_stress", 0)]
res = []
for case, mat in cases:
    d = os.path.join(V, "gemv", case)
    xc, xm, xe, y = rd(d + "/x_codes.bin", np.int8), rd(d + "/x_m.bin", np.int32), rd(d + "/x_e.bin", np.int32), rd(d + "/y.bin", np.int32)
    tc.use_fpga(True)
    t0 = time.time()
    yf = tc.gemv(mat, xc, xm, xe, len(y))
    tf = time.time() - t0
    tc.use_fpga(False)
    t0 = time.time()
    yc = tc.gemv(mat, xc, xm, xe, len(y))
    tcpu = time.time() - t0
    ok_f, ok_c = int((yf != y).sum()), int((yc != y).sum())
    print("  %-18s FPGA %s (%d mismatches, %.2f ms) | ARM %s (%.1f ms)" % (case, "PASS" if ok_f == 0 else "FAIL", ok_f, 1e3 * tf,
                                                                       "PASS" if ok_c == 0 else "FAIL", 1e3 * tcpu))
    res.append({"case": case, "fpga_mismatch": ok_f, "arm_mismatch": ok_c, "fpga_ms": 1e3 * tf, "arm_ms": 1e3 * tcpu})
R["gemv"] = res
tc.use_fpga(True)

# ------------------------------------------------------------------ 2. whole model vs golden
print("\n== 2. Whole model (FPGA + ARM) vs golden, token by token")
d = os.path.join(V, "token", "chat_capital_of_japan")
ids = rd(d + "/ids.bin", np.int32)
ti, tv = rd(d + "/top40_ids.bin", np.int32).reshape(-1, 40), rd(d + "/top40_values.bin", np.int32).reshape(-1, 40)
tc.reset()
bad_pos = 0
for p, t in enumerate(ids):
    gi, gv = tc.step(t)
    if not (np.array_equal(gi, ti[p]) and np.array_equal(gv, tv[p])):
        bad_pos += 1
print("  %d positions, %d differ from golden -> %s" % (len(ids), bad_pos, "BIT-EXACT" if bad_pos == 0 else "MISMATCH"))
R["token"] = {"positions": len(ids), "positions_differing": bad_pos}

# ------------------------------------------------------------------ 3. speed
print("\n== 3. Speed")
prompt = tc.tok.encode(tc.tok.chat_prompt("Tell me about the history of the bicycle."))
out, t = tc.generate(prompt, max_new_tokens=48)
gbps = bytes_per_token * t["fpga_calls"] / 211 / max(t["fpga_s"], 1e-9) / 1e9
print("  FPGA: %d prompt tok in %.1f s, %d new tok at %.2f tok/s; FPGA busy %.0f%%, weight stream %.2f GB/s while busy"
      % (t["prompt_tokens"], t["prompt_s"], t["new_tokens"], t["tok_per_s"], 100 * t["fpga_s"] / t["total_s"], gbps))
R["speed_fpga"] = dict(t, stream_GBps=gbps)
tc.use_fpga(False)
tc.reset()
t0 = time.time()
for x in prompt[:3]:
    tc.step(x)
arm = (time.time() - t0) / 3
print("  ARM only: %.2f s/token (%.3f tok/s)" % (arm, 1 / arm))
R["speed_arm_only_s_per_token"] = arm
tc.use_fpga(True)

# ------------------------------------------------------------------ 4. chat
print("\n== 4. Chat")
R["chat"] = []
for q in ("What is the capital of Japan?", "Write a Python function that adds two numbers.", "How can I improve my sleep?"):
    print("\nUSER: " + q + "\nTINYCHAT: ", end="")
    a = tc.chat(q, max_new_tokens=128)
    R["chat"].append({"q": q, "a": a, "timing": tc.last_timing})

os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
with open(os.path.join(HERE, "results", "test_hw.json"), "w") as f:
    json.dump(R, f, indent=1, default=float)
print("\nsaved results/test_hw.json")
