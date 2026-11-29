"""Measure value ranges inside the INT8 model to choose fixed-point formats."""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from tinyllm import data
from tinyllm.common import load_tokenizer, matrix_names, QUANT_DIR, RESULTS
from tinyllm.store import load_quant_model
from tinyllm.quant import configure

tok = load_tokenizer()
model, q, snap = load_quant_model()
names = matrix_names()
configure(model, q, {n: 8 for n in names})
x = torch.cat([data.chat_test_set(tok)[:4], data.wikitext_test_ids(tok)[:4*512].view(4, 512)])
st = {}
def upd(k, t):
    t = t.detach().float()
    a = t.abs()
    d = st.setdefault(k, {"max": 0.0, "p999": 0.0, "min_nz": 1e9})
    d["max"] = max(d["max"], a.max().item())
    d["p999"] = max(d["p999"], torch.quantile(a.flatten()[:1_000_000], 0.999).item())
hooks = []
for l, b in enumerate(model.model.layers):
    for m in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"):
        mod = getattr(b.self_attn if m[0] in "qkvo" else b.mlp, m)
        hooks.append(mod.register_forward_hook(lambda mod, i, o, m=m: (upd(m + ".in", i[0]), upd(m + ".out", o), None)[-1]))
    hooks.append(b.register_forward_hook(lambda mod, i, o: (upd("residual", o[0] if isinstance(o, tuple) else o), None)[-1]))
    hooks.append(b.input_layernorm.register_forward_hook(lambda mod, i, o: (upd("norm.in", i[0]), upd("norm.out", o), None)[-1]))
with torch.no_grad():
    for i in range(0, len(x), 2):
        out = model(input_ids=x[i:i+2], use_cache=False)
        upd("logits", out.logits)
# attention scores: recompute q.k/8 for a sample by hooking q/k (after rope approximate by pre-rope norms)
w = {}
w["norm_weights"] = [min(min(a.abs().min().item(), b.abs().min().item()) for a, b in snap["norms"].values()),
                     max(max(a.abs().max().item(), b.abs().max().item()) for a, b in snap["norms"].values())]
w["final_norm"] = [model.model.norm.weight.abs().min().item(), model.model.norm.weight.abs().max().item()]
fw = torch.load(QUANT_DIR / "final" / "weights_final.pt")
es = fw["embed_scales"]; w["embed_scale"] = [es.min().item(), es.max().item()]
allsc = torch.cat([m["scales_bf16"].float().flatten() for m in fw["matrices"].values()])
w["w_scale_log2"] = [allsc.log2().min().item(), allsc.log2().max().item()]
w["codes_minmax"] = [min(m["codes"].min().item() for m in fw["matrices"].values()), max(m["codes"].max().item() for m in fw["matrices"].values())]
print(json.dumps({"acts": st, "params": w}, indent=1))
print(fw.keys(), fw["config"], list(fw["matrices"]["L00.q_proj"].keys()), fw["matrices"]["L00.q_proj"]["codes"].shape, fw["matrices"]["L00.q_proj"]["scales_bf16"].shape)
