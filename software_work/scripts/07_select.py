"""Step 7: apply the quality gate, pick the best configuration, freeze and export it.

Gate (vs FP32, from planning/04_software_testing.md §4.3):
  WikiText-2 perplexity  <= +3%
  chat top-1 agreement   >= 92%
  ARC-Easy, HellaSwag    within 1 point
  TruthfulQA-MC2, IFEval within 2 points
Best = the passing config with the fewest weight bytes per token.

Exports quant/final/: bit_map.json, weights_final.pt (integer codes + bf16 scales per matrix,
AWQ-folded norms, INT8 embedding table + per-row scales, final norm) for the golden model / HLS.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch

from tinyllm.common import QUANT_DIR, RESULTS, load_json, log_progress, matrix_names, save_json
from tinyllm.store import load_quant_model

full = {p.stem: load_json(p) for p in (RESULTS / "full").glob("*.json")}
fp = full["FP32"]
ft = fp["tasks"]


def gate(r):
    t = r["tasks"]
    checks = {
        "ppl<=+3%": 100 * (r["wikitext_ppl"] / fp["wikitext_ppl"] - 1) <= 3.0,
        "top1>=92%": r["chat"]["top1"] >= 0.92,
        "ARC-E within 1pt": 100 * (ft["arc_easy"] - t["arc_easy"]) <= 1.0,
        "HellaSwag within 1pt": 100 * (ft["hellaswag"] - t["hellaswag"]) <= 1.0,
        "TQA within 2pt": 100 * (ft["truthfulqa_mc2"] - t["truthfulqa_mc2"]) <= 2.0,
    }
    if "ifeval_prompt_strict" in t and "ifeval_prompt_strict" in ft:
        checks["IFEval within 2pt"] = 100 * (ft["ifeval_prompt_strict"] - t["ifeval_prompt_strict"]) <= 2.0
    return checks


table = {}
for name, r in full.items():
    if name == "FP32":
        continue
    c = gate(r)
    table[name] = {"MB_per_token": r["MB_per_token"], "pass": all(c.values()), "checks": c,
                   "ppl_pct": 100 * (r["wikitext_ppl"] / fp["wikitext_ppl"] - 1), "top1": r["chat"]["top1"]}
passing = [k for k, v in table.items() if v["pass"]]
mixed_passing = [k for k in passing if k.startswith("M")]
pool = mixed_passing or passing
auto_best = min(pool, key=lambda k: table[k]["MB_per_token"]) if pool else "INT8"
# TQ_FORCE=<config> lets the user override the automatic choice (it must still pass the gate)
import os
best = os.environ.get("TQ_FORCE", auto_best)
assert best in passing, f"{best} does not pass the quality gate"
save_json({"best": best, "auto_best": auto_best, "user_override": best != auto_best,
           "passing": passing, "gate": table}, RESULTS / "final_selection.json")

# ---- export the frozen model
names = matrix_names()
model, q, snap = load_quant_model()
if best.startswith("M"):
    bm = {k: int(v) for k, v in load_json(QUANT_DIR / f"bit_map_{best}.json")["bit_map"].items()}
else:
    bm = {n: int(best[-1]) for n in names}
out = {"config": best, "awq_folded": snap["awq"], "group": 32, "matrices": {}}
for n in names:
    b = bm[n]
    dq, s = (snap["w4"][n], snap["s4"][n]) if b == 4 else (snap["w8"][n], snap["s8"][n])
    codes = torch.round(dq.reshape(dq.shape[0], -1, 32) / s.unsqueeze(-1)).reshape(dq.shape)
    assert torch.allclose(codes.reshape(dq.shape[0], -1, 32) * s.unsqueeze(-1), dq.reshape(dq.shape[0], -1, 32), atol=1e-6)
    out["matrices"][n] = {"bits": b, "codes": codes.to(torch.int8), "scales_bf16": s.to(torch.bfloat16)}
emb = model._tq_embed32
es = emb.abs().amax(1, keepdim=True) / 127.0
out["embed_codes"] = torch.clamp(torch.round(emb / es), -128, 127).to(torch.int8)
out["embed_scales"] = es.squeeze(1)
out["norms"] = {l: {"input_layernorm": a, "post_attention_layernorm": b} for l, (a, b) in snap["norms"].items()}
out["final_norm"] = model.model.norm.weight.clone()
(QUANT_DIR / "final").mkdir(exist_ok=True)
torch.save(out, QUANT_DIR / "final" / "weights_final.pt")
save_json({"config": best, "bit_map": bm, "MB_per_token": table.get(best, {}).get("MB_per_token")},
          QUANT_DIR / "final" / "bit_map.json")
log_progress("S7 Selection", f"passing configs: {passing or 'none'}; BEST = {best} "
             f"({table[best]['MB_per_token']:.1f} MB/token, ppl +{table[best]['ppl_pct']:.2f}%, "
             f"top-1 {100 * table[best]['top1']:.1f}%); exported to quant/final/")
