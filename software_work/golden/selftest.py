"""Quick self-checks: fast GEMV == integer GEMV, prefill == token-by-token, golden vs fake-quant."""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
import torch.nn.functional as F
from golden import fixedpoint as fx
from golden.model import GoldenModel, to_float
from tinyllm import data
from tinyllm.common import load_tokenizer, matrix_names
from tinyllm.store import load_quant_model
from tinyllm.quant import configure

torch.manual_seed(0)
t0 = time.time(); gm = GoldenModel(); print("load", time.time() - t0)
# 1. fast gemv == integer gemv
for n in ("L00.q_proj", "L05.k_proj", "L10.gate_proj", "L10.down_proj"):
    W = gm.mats[n]
    x = (torch.randn(3, W.N) * 2 ** 16).to(torch.int64) * torch.randint(1, 50, (3, 1))
    xc, xm, xe = fx.act_quant(x, 32)
    a, b = fx.gemv(xc, xm, xe, W), fx.gemv_int(xc, xm, xe, W)
    print("gemv exact", n, bool((a == b).all()))
tok = load_tokenizer()
ids = data.chat_test_set(tok)[0, :96]
# 2. prefill == token by token (first 24 tokens)
c1 = gm.new_cache(); L1 = gm.forward(ids[:24], c1)
c2 = gm.new_cache(); L2 = torch.cat([gm.forward(ids[i:i + 1], c2) for i in range(24)])
c3 = gm.new_cache(); L3 = torch.cat([gm.forward(ids[:10], c3), gm.forward(ids[10:24], c3)])
print("prefill==decode", bool((L1 == L2).all()), "split prefill", bool((L1 == L3).all()))
# 3. vs fake-quant
t0 = time.time(); c = gm.new_cache(); G = to_float(gm.forward(ids, c)).float(); print("golden 96 tok", time.time() - t0, fx.STATS)
model, q, _ = load_quant_model(); configure(model, q, {n: 8 for n in matrix_names()})
with torch.no_grad():
    R = model(input_ids=ids[None], use_cache=False).logits[0].float()
lg, lr = F.log_softmax(G, -1), F.log_softmax(R, -1)
print("top1 agree golden vs fakequant", (G.argmax(-1) == R.argmax(-1)).float().mean().item(),
      "KL", (lr.exp() * (lr - lg)).sum(-1).mean().item(), "max|dlogit|", (G - R).abs().max().item())
t0 = time.time(); c = gm.new_cache(); gm.forward(ids[:512] if len(ids) >= 512 else data.chat_test_set(tok)[1], c); print("golden 512 tok", time.time() - t0)
