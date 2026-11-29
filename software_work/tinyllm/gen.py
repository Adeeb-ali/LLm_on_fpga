"""Batched greedy generation with the chat template (left padding)."""
import torch


@torch.no_grad()
def chat_generate(model, tok, prompts, max_new_tokens=128, bs=16):
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    texts = [tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True, tokenize=False)
             for p in prompts]
    outs = []
    for i in range(0, len(texts), bs):
        enc = tok(texts[i:i + bs], return_tensors="pt", padding=True, add_special_tokens=False)
        g = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                           pad_token_id=tok.pad_token_id)
        for row in g[:, enc["input_ids"].shape[1]:]:
            ids = row.tolist()
            if tok.pad_token_id in ids:
                pass
            outs.append({"ids": ids, "text": tok.decode(row, skip_special_tokens=True).strip()})
    return outs


def first_divergence(a, b, eos_ids):
    """Index of the first differing token (stops at EOS); -1 if identical."""
    def cut(x):
        for j, t in enumerate(x):
            if t in eos_ids:
                return x[:j]
        return x
    a, b = cut(a), cut(b)
    for j, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return j
    return -1 if len(a) == len(b) else min(len(a), len(b))
