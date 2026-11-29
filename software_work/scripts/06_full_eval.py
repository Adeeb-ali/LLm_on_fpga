"""Step 6: full test suite (quality gate) on the candidate configurations.

Usage: python scripts/06_full_eval.py FP32 INT8 INT4 M1 M2 M3      (any subset; default: all)

Per config:
  WikiText-2 test perplexity (1024-token windows)
  Held-out Dolly chat: teacher-forced top-1 / top-5 agreement and KL vs FP32
  Demo set (50 prompts): greedy answers vs FP32 (exact match of first 32 tokens, first divergence, ROUGE-L)
  Dolly test (300, stratified): ROUGE-L vs the human answer and vs the FP32 answer
  lm-eval: ARC-Easy (500), HellaSwag (500), TruthfulQA-MC2 (200), IFEval (541, chat template)
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch

from tinyllm import data
from tinyllm.common import CACHE, EVAL_DIR, QUANT_DIR, REF_DIR, RESULTS, load_json, load_tokenizer, log_progress, matrix_names, save_json
from tinyllm.gen import chat_generate, first_divergence
from tinyllm.metrics import compare, rouge_l, wikitext_ppl
from tinyllm.quant import bytes_per_token, configure, fp32_config
from tinyllm.store import load_quant_model

OUT = RESULTS / "full"
OUT.mkdir(exist_ok=True)
configs = sys.argv[1:] or ["FP32", "INT8", "INT4", "M1", "M2", "M3"]
SKIP_IFEVAL = bool(int(__import__("os").environ.get("TQ_SKIP_IFEVAL", "0")))

tok = load_tokenizer()
names = matrix_names()
model, q, snap = load_quant_model()
wt = data.wikitext_test_ids(tok)
chat = data.chat_test_set(tok)
ref_chat = torch.load(CACHE / "ref_chat_logp.pt")
demo_ref = [json.loads(l) for l in open(REF_DIR / "demo_fp32.jsonl")]
dolly = data.dolly_test_examples(300)
eos = {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")}


def dolly_prompt(ex):
    return ex["instruction"] + (("\n\n" + ex["context"]) if ex["context"] else "")


def set_config(name):
    if name == "FP32":
        fp32_config(model, q)
        return {n: 32 for n in names}
    if name in ("INT8", "INT4"):
        bm = {n: int(name[-1]) for n in names}
    else:
        bm = {k: int(v) for k, v in load_json(QUANT_DIR / f"bit_map_{name}.json")["bit_map"].items()}
    configure(model, q, bm)
    return bm


def lm_eval_tasks():
    import lm_eval
    from lm_eval.models.huggingface import HFLM
    lm = HFLM(pretrained=model, tokenizer=tok, batch_size=16, max_length=2048)
    res = {}
    for task, limit, metric in (("arc_easy", 500, "acc_norm,none"), ("hellaswag", 500, "acc_norm,none"),
                                ("truthfulqa_mc2", 200, "acc,none")):
        r = lm_eval.simple_evaluate(model=lm, tasks=[task], limit=limit, log_samples=False, verbosity="ERROR")
        res[task] = r["results"][task][metric]
        print(task, res[task], flush=True)
    if not SKIP_IFEVAL:
        r = lm_eval.simple_evaluate(model=lm, tasks=["ifeval"], apply_chat_template=True, log_samples=False,
                                    gen_kwargs="max_gen_toks=384", verbosity="ERROR")
        rr = r["results"]["ifeval"]
        res["ifeval_prompt_strict"] = rr["prompt_level_strict_acc,none"]
        res["ifeval_inst_strict"] = rr["inst_level_strict_acc,none"]
        print("ifeval", res["ifeval_prompt_strict"], flush=True)
    return res


for name in configs:
    t0 = time.time()
    bm = set_config(name)
    r = {"config": name, "MB_per_token": bytes_per_token(bm, q) / 1e6,
         "n_int4": sum(1 for v in bm.values() if v == 4), "n_int8": sum(1 for v in bm.values() if v == 8)}
    r["wikitext_ppl"] = wikitext_ppl(model, wt)
    r["chat"] = compare(model, chat, ref_chat)
    print(name, "ppl", r["wikitext_ppl"], "chat", r["chat"], flush=True)

    outs = chat_generate(model, tok, [d["prompt"] for d in demo_ref], max_new_tokens=128)
    ex32, div, rl = 0, [], []
    for d, o in zip(demo_ref, outs):
        fd = first_divergence(o["ids"], d["ids"], eos)
        ex32 += int(fd == -1 or fd >= 32)
        div.append(128 if fd == -1 else fd)
        rl.append(rouge_l(o["text"], d["text"]))
    r["demo"] = {"exact32": ex32 / len(outs), "mean_first_div": sum(div) / len(div), "rougeL_vs_fp32": sum(rl) / len(rl)}
    with open(OUT / f"demo_{name}.jsonl", "w") as f:
        for d, o in zip(demo_ref, outs):
            f.write(json.dumps({"group": d["group"], "prompt": d["prompt"], "fp32": d["text"], "answer": o["text"]}) + "\n")

    douts = chat_generate(model, tok, [dolly_prompt(e) for e in dolly], max_new_tokens=128)
    with open(OUT / f"dolly_{name}.jsonl", "w") as f:
        for e, o in zip(dolly, douts):
            f.write(json.dumps({"id": e["id"], "category": e["category"], "answer": o["text"], "ids": o["ids"]}) + "\n")
    r["dolly_rougeL_vs_ref"] = sum(rouge_l(o["text"], e["response"]) for e, o in zip(dolly, douts)) / len(dolly)
    fp_path = OUT / "dolly_FP32.jsonl"
    if fp_path.exists():
        fp_ans = [json.loads(l)["answer"] for l in open(fp_path)]
        r["dolly_rougeL_vs_fp32"] = sum(rouge_l(o["text"], a) for o, a in zip(douts, fp_ans)) / len(fp_ans)

    r["tasks"] = lm_eval_tasks()
    r["seconds"] = time.time() - t0
    save_json(r, OUT / f"{name}.json")
    t = r["tasks"]
    log_progress("S6 Full testing",
                 f"{name}: {r['MB_per_token']:.1f} MB/tok, WikiText ppl {r['wikitext_ppl']:.3f}, chat top-1 "
                 f"{100 * r['chat']['top1']:.1f}%, ARC-E {100 * t['arc_easy']:.1f}, HellaSwag {100 * t['hellaswag']:.1f}, "
                 f"TQA {100 * t['truthfulqa_mc2']:.1f}, IFEval {100 * t.get('ifeval_prompt_strict', float('nan')):.1f} "
                 f"({r['seconds'] / 60:.0f} min)")
