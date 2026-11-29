"""Step 3: build the best INT4 (and INT8) version of every matrix.

Compares, for an all-INT4 model (W4A8, INT8 KV, INT8 embeddings):
  RTN, AWQ+RTN, GPTQ, AWQ+GPTQ
and INT8 RTN on the base and the AWQ model. The winner's weights are saved to quant/ and
used by the sensitivity study and the bit allocation.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch

from tinyllm import data
from tinyllm.awq import apply_awq
from tinyllm.common import CACHE, QUANT_DIR, RESULTS, load_fp32_model, load_tokenizer, log_progress, matrix_names, save_json
from tinyllm.gptq import run_gptq
from tinyllm.metrics import compare, wikitext_ppl
from tinyllm.quant import configure, rtn_quant, wrap_model

tok = load_tokenizer()
names = matrix_names()
calib = data.calibration_set(tok)
proxy = data.proxy_set(tok)
wt = data.wikitext_test_ids(tok)
ref = torch.load(CACHE / "ref_proxy_logp.pt")
fp32_ppl = __import__("json").load(open(Path(__file__).resolve().parents[1] / "reference" / "reference_summary.json"))["wikitext2_ppl_fp32"]


def fresh():
    m = load_fp32_model()
    return m, wrap_model(m, names)


def evaluate(model, q, bits, label):
    configure(model, q, {n: bits for n in names})
    r = compare(model, proxy, ref)
    r["wikitext_ppl"] = wikitext_ppl(model, wt)
    r["ppl_increase_pct"] = 100 * (r["wikitext_ppl"] / fp32_ppl - 1)
    print(label, r, flush=True)
    return r


def snapshot(model, q, w4_scales, w8_scales, awq):
    return {
        "awq": awq,
        "w32": {n: ql.w32.clone() for n, ql in q.items()},
        "w8": {n: ql.w8.clone() for n, ql in q.items()},
        "w4": {n: ql.w4.clone() for n, ql in q.items()},
        "s8": w8_scales, "s4": w4_scales,
        "norms": {l: (b.input_layernorm.weight.clone(), b.post_attention_layernorm.weight.clone())
                  for l, b in enumerate(model.model.layers)},
    }


results, snaps = {}, {}
t0 = time.time()
for awq in (False, True):
    tag = "AWQ+" if awq else ""
    model, q = fresh()
    alphas = apply_awq(model, q, calib) if awq else None
    if awq:
        save_json(alphas, RESULTS / "awq_alphas.json")
    s8 = {}
    for n, ql in q.items():
        _, s8[n], ql.w8 = rtn_quant(ql.w32, 8)
    results[f"{tag}RTN-INT8"] = evaluate(model, q, 8, f"{tag}RTN-INT8")

    s4 = {}
    for n, ql in q.items():
        _, s4[n], ql.w4 = rtn_quant(ql.w32, 4)
    results[f"{tag}RTN-INT4"] = evaluate(model, q, 4, f"{tag}RTN-INT4")
    snaps[f"{tag}RTN"] = QUANT_DIR / f"cand_{tag}RTN.pt"
    torch.save(snapshot(model, q, s4, s8, awq), snaps[f"{tag}RTN"])
    log_progress("S3 INT4 methods", f"{tag}RTN INT4: WikiText ppl +{results[f'{tag}RTN-INT4']['ppl_increase_pct']:.1f}%, "
                 f"top-1 {100 * results[f'{tag}RTN-INT4']['top1']:.1f}%")

    g = run_gptq(model, q, calib, bits=4, bs=4, log=lambda s: print(s, flush=True))
    s4g = {n: v[1] for n, v in g.items()}
    results[f"{tag}GPTQ-INT4"] = evaluate(model, q, 4, f"{tag}GPTQ-INT4")
    snaps[f"{tag}GPTQ"] = QUANT_DIR / f"cand_{tag}GPTQ.pt"
    torch.save(snapshot(model, q, s4g, s8, awq), snaps[f"{tag}GPTQ"])
    del g, model, q
    import gc; gc.collect()
    log_progress("S3 INT4 methods", f"{tag}GPTQ INT4: WikiText ppl +{results[f'{tag}GPTQ-INT4']['ppl_increase_pct']:.1f}%, "
                 f"top-1 {100 * results[f'{tag}GPTQ-INT4']['top1']:.1f}%")
    save_json(results, RESULTS / "int4_methods.json")

# pick the INT4 method with the lowest proxy KL (ties -> lower ppl)
best = min(snaps, key=lambda k: (results[f"{k}-INT4"]["kl"], results[f"{k}-INT4"]["wikitext_ppl"]))
import shutil
shutil.copy(snaps[best], QUANT_DIR / "weights_candidates.pt")
save_json({"best_int4_method": best, "results": results, "seconds": time.time() - t0}, RESULTS / "int4_methods.json")
log_progress("S3 INT4 methods", f"best INT4 method = {best} (KL {results[best + '-INT4']['kl']:.4f}, "
             f"ppl +{results[best + '-INT4']['ppl_increase_pct']:.1f}%); weights saved to quant/weights_candidates.pt")
