"""Quality of the bit-exact golden model vs FP32, next to the fake-quant INT8 model (gate of planning/05).

  - held-out Dolly chat (16 x 512): teacher-forced ppl, top-1/top-5 agreement and KL vs FP32
  - WikiText-2 test perplexity on the first N windows of 1024 tokens (golden is slow; same windows for all)
  - demo set (50 prompts): greedy answers with the KV cache, compared with FP32 and the fake-quant INT8 answers

Usage: python golden/eval_golden.py [n_wikitext_windows=40]
Writes results/golden/golden_eval.json and results/golden/demo_golden.jsonl
"""
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
import torch.nn.functional as F

from golden import fixedpoint as fx
from golden.model import GoldenModel, to_float, topk
from tinyllm import data
from tinyllm.common import CACHE, REF_DIR, RESULTS, load_fp32_model, load_tokenizer, log_progress, matrix_names, save_json
from tinyllm.gen import first_divergence
from tinyllm.metrics import rouge_l
from tinyllm.quant import configure, fp32_config
from tinyllm.store import load_quant_model

N_WIN = int(sys.argv[1]) if len(sys.argv) > 1 else 40
OUT = RESULTS / "golden"
OUT.mkdir(exist_ok=True)
tok = load_tokenizer()
eos = {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")}
gm = GoldenModel()
t_start = time.time()


def golden_logp(ids):
    return F.log_softmax(to_float(gm.forward(ids, gm.new_cache())).float(), -1)


def metrics(lp, ref, ids):
    """lp, ref: [N, T, V] log-probs; ids: [N, T]."""
    nll = -lp[:, :-1].gather(-1, ids[:, 1:].unsqueeze(-1)).sum().item()
    a5, b5 = lp.topk(5, -1).indices, ref.topk(5, -1).indices
    return {"ppl": math.exp(nll / ids[:, 1:].numel()),
            "top1": (lp.argmax(-1) == ref.argmax(-1)).float().mean().item(),
            "kl": (ref.exp() * (ref - lp)).sum(-1).mean().item(),
            "top5": (a5.unsqueeze(-1) == b5.unsqueeze(-2)).any(-1).float().mean().item()}


res = {"n_wikitext_windows": N_WIN, "switches": dict(fx.SW)}

# ---------------------------------------------------------------- chat set vs FP32
chat = data.chat_test_set(tok)
ref = torch.load(CACHE / "ref_chat_logp.pt", mmap=True)   # memory-mapped: ~800 MB stays on disk
model, q, _ = load_quant_model()
names = matrix_names()
acc = {"golden": [], "fakequant": []}
for i in range(len(chat)):
    r = ref[i:i + 1].float()
    g = golden_logp(chat[i]).unsqueeze(0)
    configure(model, q, {n: 8 for n in names})
    with torch.no_grad():
        f = F.log_softmax(model(input_ids=chat[i:i + 1], use_cache=False).logits.float(), -1)
    acc["golden"].append(metrics(g, r, chat[i:i + 1]))
    acc["fakequant"].append(metrics(f, r, chat[i:i + 1]))
    # agreement golden vs fake-quant
    acc.setdefault("g_vs_fq_top1", []).append((g.argmax(-1) == f.argmax(-1)).float().mean().item())
    print(f"chat {i}: golden {acc['golden'][-1]}  fq {acc['fakequant'][-1]}", flush=True)
del ref


def mean(lst, k):
    return sum(d[k] for d in lst) / len(lst)


res["chat"] = {w: {k: mean(acc[w], k) for k in ("top1", "kl", "top5")} for w in ("golden", "fakequant")}
for w in ("golden", "fakequant"):
    res["chat"][w]["ppl"] = math.exp(sum(math.log(d["ppl"]) for d in acc[w]) / len(acc[w]))
res["chat"]["golden_vs_fakequant_top1"] = sum(acc["g_vs_fq_top1"]) / len(chat)
log_progress("G Golden eval", f"chat: golden top-1 {100 * res['chat']['golden']['top1']:.2f}% KL {res['chat']['golden']['kl']:.4f} | "
             f"fake-quant top-1 {100 * res['chat']['fakequant']['top1']:.2f}% KL {res['chat']['fakequant']['kl']:.4f}")

# ---------------------------------------------------------------- WikiText-2 (first N windows)
wt = data.wikitext_test_ids(tok)
x = wt[: N_WIN * 1024].view(N_WIN, 1024)
nll = {"golden": 0.0, "fakequant": 0.0, "fp32": 0.0}
n = 0
fp = load_fp32_model()
for i in range(N_WIN):
    xi = x[i:i + 1]
    tgt = xi[:, 1:].unsqueeze(-1)
    g = golden_logp(x[i]).unsqueeze(0)
    nll["golden"] += -g[:, :-1].gather(-1, tgt).sum().item()
    with torch.no_grad():
        configure(model, q, {n_: 8 for n_ in names})
        f = F.log_softmax(model(input_ids=xi, use_cache=False).logits.float(), -1)
        nll["fakequant"] += -f[:, :-1].gather(-1, tgt).sum().item()
        p = F.log_softmax(fp(input_ids=xi, use_cache=False).logits.float(), -1)
        nll["fp32"] += -p[:, :-1].gather(-1, tgt).sum().item()
    n += tgt.numel()
    if i % 5 == 4:
        print(f"wikitext {i + 1}/{N_WIN}:", {k: round(math.exp(v / n), 3) for k, v in nll.items()},
              f"{(time.time() - t_start) / 60:.0f} min", flush=True)
res["wikitext"] = {k: math.exp(v / n) for k, v in nll.items()}
res["wikitext"]["golden_pct_vs_fp32"] = 100 * (res["wikitext"]["golden"] / res["wikitext"]["fp32"] - 1)
res["wikitext"]["fakequant_pct_vs_fp32"] = 100 * (res["wikitext"]["fakequant"] / res["wikitext"]["fp32"] - 1)
del fp, model
log_progress("G Golden eval", f"WikiText ({N_WIN} windows): FP32 {res['wikitext']['fp32']:.3f}, fake-quant "
             f"{res['wikitext']['fakequant']:.3f} (+{res['wikitext']['fakequant_pct_vs_fp32']:.2f}%), golden "
             f"{res['wikitext']['golden']:.3f} (+{res['wikitext']['golden_pct_vs_fp32']:.2f}%)")

# ---------------------------------------------------------------- demo generation (KV cache, token by token)
demo_ref = [json.loads(l) for l in open(REF_DIR / "demo_fp32.jsonl")]
fq_demo = [json.loads(l) for l in open(RESULTS / "full" / "demo_INT8.jsonl")]
ex32, div, rl, rl_fq, outs = 0, [], [], [], []
t0 = time.time()
n_tok = 0
for d, fqd in zip(demo_ref, fq_demo):
    text = tok.apply_chat_template([{"role": "user", "content": d["prompt"]}], add_generation_prompt=True, tokenize=False)
    ids = torch.tensor(tok(text, add_special_tokens=False)["input_ids"])
    cache = gm.new_cache()
    logits = gm.forward(ids, cache)[-1]
    gen = []
    for _ in range(128):
        nxt = int(topk(logits, 1)[0][0])
        gen.append(nxt)
        if nxt in eos:
            break
        logits = gm.forward(torch.tensor([nxt]), cache)[-1]
    n_tok += len(gen)
    ans = tok.decode(gen, skip_special_tokens=True).strip()
    fd = first_divergence(gen, d["ids"], eos)
    ex32 += int(fd == -1 or fd >= 32)
    div.append(128 if fd == -1 else fd)
    rl.append(rouge_l(ans, d["text"]))
    rl_fq.append(rouge_l(ans, fqd["answer"]))
    outs.append({"group": d["group"], "prompt": d["prompt"], "fp32": d["text"], "fakequant_int8": fqd["answer"],
                 "golden": ans, "ids": gen})
res["demo"] = {"exact32_vs_fp32": ex32 / len(outs), "mean_first_div": sum(div) / len(div),
               "rougeL_vs_fp32": sum(rl) / len(rl), "rougeL_vs_fakequant": sum(rl_fq) / len(rl_fq),
               "ms_per_token_python": 1000 * (time.time() - t0) / n_tok}
with open(OUT / "demo_golden.jsonl", "w") as f:
    for o in outs:
        f.write(json.dumps(o) + "\n")
res["stats"] = dict(fx.STATS)
res["minutes"] = (time.time() - t_start) / 60
save_json(res, OUT / "golden_eval.json")
log_progress("G Golden eval", f"demo: golden exact-32 vs FP32 {100 * res['demo']['exact32_vs_fp32']:.0f}% "
             f"(fake-quant INT8: 70%), ROUGE-L vs FP32 {res['demo']['rougeL_vs_fp32']:.3f} (fake-quant 0.769); "
             f"saturations {fx.STATS}")
print(json.dumps(res, indent=1))
