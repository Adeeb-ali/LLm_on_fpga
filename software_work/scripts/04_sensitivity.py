"""Step 4: per-matrix sensitivity.

Start from the all-INT8 model (W8A8, INT8 KV, INT8 embeddings). Move ONE matrix to INT4,
measure the teacher-forced KL / top-1 / ppl change on the proxy set, put it back. 211 runs.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd
import torch

from tinyllm import data
from tinyllm.common import CACHE, RESULTS, load_tokenizer, log_progress, matrix_names
from tinyllm.metrics import compare
from tinyllm.quant import configure
from tinyllm.store import load_quant_model

tok = load_tokenizer()
names = matrix_names()
proxy = data.proxy_set(tok)
ref = torch.load(CACHE / "ref_proxy_logp.pt")
sel = [0, 1, 2, 3, 8, 9, 10, 11]          # 4 WikiText + 4 chat sequences (4096 tokens) for speed
x, r = proxy[sel], ref[sel]

model, q, snap = load_quant_model()
base_map = {n: 8 for n in names}
configure(model, q, base_map)
base = compare(model, x, r)
print("all-INT8 base", base, flush=True)

rows = []
t0 = time.time()
out_csv = RESULTS / "sensitivity.csv"
for i, n in enumerate(names):
    bm = dict(base_map)
    bm[n] = 4
    configure(model, q, bm)
    m = compare(model, x, r)
    params = q[n].in_features * q[n].out_features
    rows.append({"matrix": n, "layer": -1 if n == "lm_head" else int(n[1:3]), "type": n.split(".")[-1],
                 "params": params, "bytes_saved": params * 4 / 8,
                 "dKL": m["kl"] - base["kl"], "dTop1": m["top1"] - base["top1"],
                 "dPPL_pct": 100 * (m["ppl"] / base["ppl"] - 1), **{f"abs_{k}": v for k, v in m.items()}})
    if (i + 1) % 10 == 0 or i == len(names) - 1:
        pd.DataFrame(rows).to_csv(out_csv, index=False)
        eta = (time.time() - t0) / (i + 1) * (len(names) - i - 1) / 60
        print(f"{i + 1}/{len(names)} {n} dKL={rows[-1]['dKL']:.5f} eta {eta:.0f} min", flush=True)
    if (i + 1) % 50 == 0:
        log_progress("S4 Sensitivity", f"{i + 1}/211 matrices measured, about {eta:.0f} min left")

df = pd.DataFrame(rows)
df["kl_per_MB"] = df["dKL"] / (df["bytes_saved"] / 1e6)
df.to_csv(out_csv, index=False)
top = df.sort_values("dKL", ascending=False).head(5)["matrix"].tolist()
low = df.sort_values("dKL").head(5)["matrix"].tolist()
log_progress("S4 Sensitivity", f"done in {(time.time() - t0) / 60:.0f} min. Most sensitive: {', '.join(top)}. "
             f"Least sensitive: {', '.join(low)}")
