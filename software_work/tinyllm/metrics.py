"""Quality metrics: perplexity, teacher-forced top-1 agreement and KL divergence against FP32."""
import math

import torch
import torch.nn.functional as F


@torch.no_grad()
def logits_of(model, x):
    return model(input_ids=x, use_cache=False).logits.float()


@torch.no_grad()
def reference_logp(model, x, bs=4):
    """FP32 log-probs for a fixed token set, stored as fp16 [N, T, V]."""
    outs = []
    for i in range(0, len(x), bs):
        outs.append(F.log_softmax(logits_of(model, x[i:i + bs]), -1).half())
    return torch.cat(outs)


@torch.no_grad()
def compare(model, x, ref_logp, bs=2):
    """Teacher-forced metrics vs FP32 on token set x.

    Returns ppl (next-token), top1 agreement with FP32, mean KL(FP32 || model), top-5 overlap.
    """
    nll, n, agree, kl_sum, top5 = 0.0, 0, 0, 0.0, 0.0
    for i in range(0, len(x), bs):
        xb = x[i:i + bs]
        lp = F.log_softmax(logits_of(model, xb), -1)
        rp = ref_logp[i:i + bs].float()
        tgt = xb[:, 1:]
        nll += -lp[:, :-1].gather(-1, tgt.unsqueeze(-1)).sum().item()
        n += tgt.numel()
        agree += (lp.argmax(-1) == rp.argmax(-1)).sum().item()
        kl_sum += (rp.exp() * (rp - lp)).sum(-1).sum().item()
        a5 = lp.topk(5, -1).indices
        b5 = rp.topk(5, -1).indices
        top5 += (a5.unsqueeze(-1) == b5.unsqueeze(-2)).any(-1).float().mean(-1).sum().item()
    tok = x.numel()
    return {"ppl": math.exp(nll / n), "top1": agree / tok, "kl": kl_sum / tok, "top5": top5 / tok}


@torch.no_grad()
def wikitext_ppl(model, ids, seq=1024, bs=2):
    """Non-overlapping 1024-token windows (the demo's context cap)."""
    n_win = len(ids) // seq
    x = ids[: n_win * seq].view(n_win, seq)
    nll, n = 0.0, 0
    for i in range(0, n_win, bs):
        xb = x[i:i + bs]
        lp = F.log_softmax(logits_of(model, xb), -1)
        nll += -lp[:, :-1].gather(-1, xb[:, 1:].unsqueeze(-1)).sum().item()
        n += xb[:, 1:].numel()
        del lp
    return math.exp(nll / n)


def rouge_l(a: str, b: str) -> float:
    """ROUGE-L F1 on whitespace tokens."""
    x, y = a.split(), b.split()
    if not x or not y:
        return 0.0
    prev = [0] * (len(y) + 1)
    for xi in x:
        cur = [0]
        for j, yj in enumerate(y):
            cur.append(prev[j] + 1 if xi == yj else max(prev[j + 1], cur[j]))
        prev = cur
    lcs = prev[-1]
    if lcs == 0:
        return 0.0
    p, r = lcs / len(x), lcs / len(y)
    return 2 * p * r / (p + r)
