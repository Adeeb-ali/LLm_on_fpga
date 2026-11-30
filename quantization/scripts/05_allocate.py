"""Step 5: quality-first bit allocation (greedy demotion from all-INT8).

Order: matrices by sensitivity per byte saved (dKL / MB), least harmful first.
Nested passes with a growing perplexity budget (vs FP32, on the proxy set): 1%, 2%, 3%.
Every pass also requires top-1 agreement with FP32 >= 92%.
A matrix moves to INT4 only if the whole model still meets the budget.
The bit map after each pass is a candidate (M1, M2, M3) for the full test suite.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd
import torch

from tinyllm import data
from tinyllm.common import CACHE, QUANT_DIR, RESULTS, load_tokenizer, log_progress, matrix_names, save_json
from tinyllm.metrics import compare
from tinyllm.quant import bytes_per_token, configure, fp32_config
from tinyllm.store import load_quant_model

import os
BUDGETS = [float(b) for b in os.environ.get("TQ_BUDGETS", "1,2,3").split(",")]  # % ppl increase vs FP32 (proxy)
TOP1_MIN = float(os.environ.get("TQ_TOP1_MIN", "0.92"))
NAMES = os.environ.get("TQ_NAMES", "M1,M2,M3").split(",")       # candidate names, one per budget
TRACE = os.environ.get("TQ_TRACE", "allocation_trace.csv")

tok = load_tokenizer()
names = matrix_names()
proxy = data.proxy_set(tok)
ref = torch.load(CACHE / "ref_proxy_logp.pt")
model, q, snap = load_quant_model()

fp32_config(model, q)
fp = compare(model, proxy, ref)
print("FP32 proxy", fp, flush=True)

sens = pd.read_csv(RESULTS / "sensitivity.csv")
sens["kl_per_MB"] = sens["dKL"].clip(lower=0) / (sens["bytes_saved"] / 1e6)
order = sens.sort_values("kl_per_MB")["matrix"].tolist()

bit_map = {n: 8 for n in names}
configure(model, q, bit_map)
cur = compare(model, proxy, ref)
trace = [{"step": 0, "pass": 0, "matrix": "-", "accepted": True, "MB_per_token": bytes_per_token(bit_map, q) / 1e6,
          "n_int4": 0, **cur, "ppl_pct": 100 * (cur["ppl"] / fp["ppl"] - 1)}]
print("all-INT8 proxy", cur, flush=True)

t0 = time.time()
step = 0
for p, budget in enumerate(BUDGETS, 1):
    for n in order:
        if bit_map[n] == 4:
            continue
        step += 1
        bit_map[n] = 4
        configure(model, q, bit_map)
        m = compare(model, proxy, ref)
        ppl_pct = 100 * (m["ppl"] / fp["ppl"] - 1)
        ok = ppl_pct <= budget and m["top1"] >= TOP1_MIN
        if not ok:
            bit_map[n] = 8
        else:
            cur = m
        n4 = sum(1 for v in bit_map.values() if v == 4)
        trace.append({"step": step, "pass": p, "matrix": n, "accepted": ok,
                      "MB_per_token": bytes_per_token(bit_map, q) / 1e6, "n_int4": n4,
                      **m, "ppl_pct": ppl_pct})
        if step % 20 == 0:
            pd.DataFrame(trace).to_csv(RESULTS / TRACE, index=False)
            print(f"pass {p} step {step}: INT4={n4} MB/tok={trace[-1]['MB_per_token']:.1f} "
                  f"ppl+{100 * (cur['ppl'] / fp['ppl'] - 1):.2f}% top1={cur['top1']:.4f} "
                  f"[{(time.time() - t0) / 60:.0f} min]", flush=True)
    mb = bytes_per_token(bit_map, q) / 1e6
    save_json({"budget_ppl_pct": budget, "top1_min": TOP1_MIN, "MB_per_token": mb,
               "proxy": cur, "proxy_ppl_pct": 100 * (cur["ppl"] / fp["ppl"] - 1),
               "bit_map": bit_map}, QUANT_DIR / f"bit_map_{NAMES[p - 1]}.json")
    pd.DataFrame(trace).to_csv(RESULTS / TRACE, index=False)
    log_progress("S5 Bit allocation",
                 f"candidate {NAMES[p - 1]} (budget +{budget:.0f}% ppl, top-1 >= {100 * TOP1_MIN:.1f}%): {sum(1 for v in bit_map.values() if v == 4)}/211 "
                 f"matrices INT4, {mb:.1f} MB/token (all-INT8 = {bytes_per_token({k: 8 for k in names}, q) / 1e6:.1f}, all-INT4 = {bytes_per_token({k: 4 for k in names}, q) / 1e6:.1f}), "
                 f"proxy ppl +{100 * (cur['ppl'] / fp['ppl'] - 1):.2f}%, top-1 {100 * cur['top1']:.1f}%")
