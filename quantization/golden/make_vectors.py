"""Test vectors for every hardware block (HLS C-sim / co-sim and on-board checks).

Writes golden/vectors/<block>/<case>/*.bin (raw little-endian) + golden/vectors/manifest.json.
Every case lists its files with dtype and shape. Inputs come from a real golden run (chat text) plus
synthetic sweeps that hit the edges (zero groups, saturation-size values, table ends).

Blocks
  act_quant  V int32 vector -> int8 codes, scale m (int32), e (int32), groups of 32 and 64
  gemv       x codes/m/e + matrix id (weights from the DDR image) -> y int32; all 5 shapes
  rmsnorm    h int32 + norm index -> x int32
  rope       x int32 [H,64] + position -> x' int32
  silu_mul   g, u int32 -> a int32
  exp_neg    d int32 (<= 0, S format) -> p int32 (Q24)  (sweep)
  attention  q [9,64] + KV cache codes/scales of context N -> out int32 [576]; N = 1, 64, 512, 1024
  topk       logits int32 [49152] -> top-40 ids, values
  token      full model: ids -> top-40 per position (prefill as decode), and full logits of the first 4 tokens
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch

from golden import fixedpoint as fx
from golden.model import GoldenModel, topk
from tinyllm import data
from tinyllm.common import load_tokenizer, matrix_names

HERE = Path(__file__).resolve().parent
VEC = HERE / "vectors"
manifest = {"weights_image": "golden/out/tinychat_INT8.bin", "formats": "docs/fixed_point_spec.md", "cases": []}
DT = {"int8": np.int8, "int32": np.int32}


def save(block, case, meta=None, **arrays):
    d = VEC / block / case
    d.mkdir(parents=True, exist_ok=True)
    files = {}
    for k, (a, dt) in arrays.items():
        a = np.asarray(a.numpy() if torch.is_tensor(a) else a)
        if dt == "int32":
            assert a.min() >= -2 ** 31 and a.max() < 2 ** 31, (block, case, k)
        a.astype(DT[dt]).tofile(d / f"{k}.bin")
        files[k] = {"dtype": dt, "shape": list(a.shape)}
    manifest["cases"].append({"block": block, "case": case, "dir": f"golden/vectors/{block}/{case}",
                              "files": files, **(meta or {})})


tok = load_tokenizer()
gm = GoldenModel()
torch.manual_seed(1)
ids = data.chat_test_set(tok)[5]                       # 512 chat tokens
long_ids = data.wikitext_test_ids(tok)[20000:21024]     # 1024 tokens for long-context attention
names = matrix_names()

# ---------------------------------------------------------------- real activations from a traced run
tr = {}
cache = gm.new_cache()
gm.forward(ids[:64], cache, trace=tr)
x_attn, x_mlp, act, fin = tr["x_attn"][-1], tr["x_mlp"][-1], tr["act"][-1], tr["final_norm"][-1]

# ---------------------------------------------------------------- act_quant
syn = torch.cat([torch.zeros(32, dtype=fx.I64),                                   # zero group
                 torch.full((32,), fx.VMAX), torch.full((32,), fx.VMIN + 1),     # extremes
                 torch.arange(-16, 16, dtype=fx.I64),                             # tiny values
                 (torch.randn(32 * 14) * 2 ** 18).to(fx.I64)])
for case, x, g in (("real_576_g32", x_attn, 32), ("real_1536_g32", act, 32), ("synthetic_576_g32", syn, 32),
                   ("real_k_g64", tr["k"][-1].reshape(-1), 64)):
    c, m, e = fx.act_quant(x.unsqueeze(0), g)
    save("act_quant", case, {"group": g}, x=(x, "int32"), codes=(c[0], "int8"), m=(m[0], "int32"), e=(e[0], "int32"))

# ---------------------------------------------------------------- gemv: every shape, every precision present
shapes = {"q_576x576": "L07.q_proj", "k_192x576": "L07.k_proj", "o_576x576": "L07.o_proj",
          "gate_1536x576": "L07.gate_proj", "down_576x1536": "L07.down_proj", "head_49152x576": "lm_head"}
for case, n in shapes.items():
    W = gm.mats[n]
    x = act if W.N == 1536 else (fin if n == "lm_head" else x_attn)
    xc, xm, xe = fx.act_quant(x.unsqueeze(0), 32)
    y = fx.gemv(xc, xm, xe, W)
    if W.O <= 1536:
        assert (y == fx.gemv_int(xc, xm, xe, W)).all()
    save("gemv", case, {"matrix": n, "matrix_index": names.index(n), "bits": W.bits, "rows": W.O, "cols": W.N},
         x_codes=(xc[0], "int8"), x_m=(xm[0], "int32"), x_e=(xe[0], "int32"), y=(y[0], "int32"))
# random-input stress case (large activation scales -> left shifts in the accumulator)
W = gm.mats["L00.q_proj"]
x = (torch.randn(1, 576) * 2 ** 24).to(fx.I64)
xc, xm, xe = fx.act_quant(x, 32)
y = fx.gemv(xc, xm, xe, W)
assert (y == fx.gemv_int(xc, xm, xe, W)).all()
save("gemv", "q_576x576_stress", {"matrix": "L00.q_proj", "matrix_index": 0, "bits": 8, "rows": 576, "cols": 576},
     x_codes=(xc[0], "int8"), x_m=(xm[0], "int32"), x_e=(xe[0], "int32"), y=(y[0], "int32"))

# ---------------------------------------------------------------- rmsnorm
h_real = gm.embed(ids[:1])[0]
_, h_last = gm.forward(ids[64:65], cache, return_hidden=True)
for case, h, ni in (("embed_L00_input", h_real, 0), ("final_hidden_final_norm", h_last[0], 60),
                    ("synthetic_massive_L10_post", torch.cat([torch.tensor([27000 << 14]), (torch.randn(575) * 2 ** 14).to(fx.I64)]), 21),
                    ("synthetic_tiny_L03_input", torch.randint(-3, 4, (576,)), 6)):
    w = gm.norm_final if ni == 60 else (gm.norm_in[ni // 2] if ni % 2 == 0 else gm.norm_post[ni // 2])
    x = fx.rmsnorm(h.unsqueeze(0), w)[0]
    save("rmsnorm", case, {"norm_index": ni, "norm_index_meaning": "2*layer (input), 2*layer+1 (post), 60 final"},
         h=(h, "int32"), x=(x, "int32"))

# ---------------------------------------------------------------- rope
cosT, sinT = fx.rope_table(8192)
for pos in (0, 1, 63, 1023, 4095, 8191):
    q = tr["q"][-1] if pos < 4096 else (torch.randn(9, 64) * 2 ** 18).to(fx.I64)
    # use pre-rope values: invert is not needed, any V vector is a valid input
    out = fx.rope(q.unsqueeze(0), cosT[pos:pos + 1], sinT[pos:pos + 1])[0]
    save("rope", f"pos_{pos}", {"position": pos}, x=(q, "int32"), y=(out, "int32"),
         cos=(cosT[pos], "int32"), sin=(sinT[pos], "int32"))

# ---------------------------------------------------------------- silu_mul
g_syn = torch.cat([torch.arange(-20 << 14, 20 << 14, 1 << 8), torch.tensor([fx.VMIN // 2, fx.VMAX // 2])])
u_syn = torch.full_like(g_syn, 3 << 14)
for case, g, u in (("real_L00", tr["gate"][-1], tr["up"][-1]), ("sweep_-20_20", g_syn, u_syn)):
    save("silu_mul", case, g=(g, "int32"), u=(u, "int32"), a=(fx.silu_mul(g, u), "int32"))

# ---------------------------------------------------------------- exp_neg sweep
d = torch.cat([torch.arange(fx.D_MIN, 1, 97), torch.tensor([0, -1, -(1 << 16), fx.D_MIN])])
save("exp_neg", "sweep", d=(d, "int32"), p=(fx.exp_neg(d), "int32"))

# ---------------------------------------------------------------- attention at contexts 1, 64, 512, 1024
for N in (1, 64, 512, 1024):
    c = gm.new_cache()
    t = {}
    assert len(long_ids[:N]) == N
    gm.forward(long_ids[:N], c, trace=t)
    kc, km, ke, vc, vm, ve = c.layers[0]
    q = t["q"][-1:]
    out = fx.attention(q, kc, km, ke, vc, vm, ve, torch.tensor([N - 1]))[0]
    assert (out == t["attn"][-1]).all()
    save("attention", f"ctx_{N}", {"layer": 0, "context": N, "query_position": N - 1, "text": "wikitext-2 test"},
         q=(q[0], "int32"), k_codes=(kc, "int8"), k_m=(km, "int32"), k_e=(ke, "int32"),
         v_codes=(vc, "int8"), v_m=(vm, "int32"), v_e=(ve, "int32"), out=(out, "int32"))

# ---------------------------------------------------------------- top-k (with forced ties)
lg = gm.forward(ids[65:66], cache)[0]
lg_t = lg.clone()
top_i, _ = topk(lg_t, 40)
lg_t[top_i[5] + 1] = lg_t[top_i[5]]           # tie with a higher id
lg_t[top_i[20] - 1] = lg_t[top_i[20]]         # tie with a lower id
for case, l in (("real", lg), ("ties", lg_t)):
    i, v = topk(l, 40)
    save("topk", case, logits=(l, "int32"), ids=(i, "int32"), values=(v, "int32"))

# ---------------------------------------------------------------- full token-level vectors
prompt = tok.apply_chat_template([{"role": "user", "content": "What is the capital of Japan?"}],
                                 add_generation_prompt=True, tokenize=False)
pids = torch.tensor(tok(prompt, add_special_tokens=False)["input_ids"])
c = gm.new_cache()
L = gm.forward(pids, c)
gen = []
nxt = int(topk(L[-1], 1)[0][0])
outs = [L]
for _ in range(24):
    gen.append(nxt)
    l1 = gm.forward(torch.tensor([nxt]), c)
    outs.append(l1)
    nxt = int(topk(l1[-1], 1)[0][0])
allids = torch.cat([pids, torch.tensor(gen)])
allL = torch.cat(outs)
ti, tv = topk(allL, 40)
save("token", "chat_capital_of_japan", {"prompt_tokens": len(pids), "generated_text": tok.decode(gen)},
     ids=(allids, "int32"), top40_ids=(ti, "int32"), top40_values=(tv, "int32"), logits_first4=(allL[:4], "int32"))

(VEC / "manifest.json").write_text(json.dumps(manifest, indent=1))
print(f"{len(manifest['cases'])} cases written to {VEC}")
print("generated:", tok.decode(gen))
