"""Step 2: FP32 reference + fake-quant sanity check.

Saves: WikiText-2 test perplexity, FP32 log-probs on the proxy and chat-test sets,
greedy answers for the 50 demo prompts. Then checks the fake-quant framework:
all-INT8 (W8A8 + INT8 KV + INT8 embeddings) must stay within ~1% of FP32 perplexity.
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch

from tinyllm import data
from tinyllm.common import (CACHE, EVAL_DIR, REF_DIR, load_fp32_model, load_tokenizer, log_progress,
                            matrix_names, save_json)
from tinyllm.gen import chat_generate
from tinyllm.metrics import compare, reference_logp, wikitext_ppl
from tinyllm.quant import configure, fp32_config, rtn_quant, wrap_model

t0 = time.time()
tok = load_tokenizer()
model = load_fp32_model()
names = matrix_names()
q = wrap_model(model, names)
fp32_config(model, q)

wt = data.wikitext_test_ids(tok)
calib = data.calibration_set(tok)
proxy = data.proxy_set(tok)
chat = data.chat_test_set(tok)
print("tokens: wikitext test", len(wt), "calib", tuple(calib.shape), "proxy", tuple(proxy.shape), "chat", tuple(chat.shape))

ppl = wikitext_ppl(model, wt)
print("FP32 WikiText-2 ppl", ppl)
torch.save(reference_logp(model, proxy), CACHE / "ref_proxy_logp.pt")
torch.save(reference_logp(model, chat), CACHE / "ref_chat_logp.pt")

prompts = json.load(open(EVAL_DIR / "demo_prompts.json"))
flat = [(g, p) for g, ps in prompts.items() for p in ps]
outs = chat_generate(model, tok, [p for _, p in flat], max_new_tokens=128)
with open(REF_DIR / "demo_fp32.jsonl", "w") as f:
    for (g, p), o in zip(flat, outs):
        f.write(json.dumps({"group": g, "prompt": p, **o}) + "\n")

# fake-quant sanity: everything INT8 round-to-nearest
for n, ql in q.items():
    ql.w8 = rtn_quant(ql.w32, 8)[2]
configure(model, q, {n: 8 for n in names}, act_q=True, kv_q=True, embed_q=True)
ppl8 = wikitext_ppl(model, wt)
ref_proxy = torch.load(CACHE / "ref_proxy_logp.pt")
m8 = compare(model, proxy, ref_proxy)
print("W8A8 ppl", ppl8, "proxy", m8)

save_json({"wikitext2_ppl_fp32": ppl, "wikitext2_ppl_w8a8_rtn": ppl8,
           "w8a8_rtn_ppl_increase_pct": 100 * (ppl8 / ppl - 1), "w8a8_rtn_proxy": m8,
           "seconds": time.time() - t0}, REF_DIR / "reference_summary.json")
ok = ppl8 / ppl - 1 < 0.01
log_progress("S2 FP32 reference",
             f"FP32 WikiText-2 ppl {ppl:.3f}; all-INT8 (RTN, W8A8, KV8) ppl {ppl8:.3f} "
             f"(+{100 * (ppl8 / ppl - 1):.2f}%) -> fake-quant sanity {'PASS' if ok else 'CHECK'}; "
             f"top-1 vs FP32 {100 * m8['top1']:.1f}%")
