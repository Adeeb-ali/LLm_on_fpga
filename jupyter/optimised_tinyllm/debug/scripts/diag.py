import os, sys, numpy as np
sys.path.insert(0, "src")
from tinychat2 import TinyChat2, REG
tc = TinyChat2()
d = "vectors/token/chat_capital_of_japan/"
ids = np.fromfile(d+"ids.bin", np.int32); ti = np.fromfile(d+"top40_ids.bin", np.int32).reshape(-1,40); tv = np.fromfile(d+"top40_values.bin", np.int32).reshape(-1,40)
for rep in range(2):
    tc.kv[:] = 0
    gi, gv = tc.step(ids[0], 0)
    print("run", rep, "ret", tc.ip.read(REG["ret"]))
    print("  hw ids ", gi[:10]); print("  gold ids", ti[0][:10])
    print("  hw val ", gv[:10]); print("  gold val", tv[0][:10])
print("same ids set:", len(set(gi)&set(ti[0])))
print("kv nonzero words after pos0:", int(np.count_nonzero(tc.kv)))
for k in ("w0","w3","kv","out","emb_word","norm_word"):
    print(k, hex(tc.ip.read(REG[k])), hex(tc.ip.read(REG[k]+4)) if k in("w0","w3","kv","out") else "")
print("phys w", hex(tc.w.physical_address), "kv", hex(tc.kv.physical_address), "out", hex(tc.out.physical_address))
