"""Datasets: WikiText-2 and Dolly-15k, split into calibration / proxy-validation / test with fixed seeds.

Calibration and proxy sets never touch the test sets used for the quality gate.
"""
import random

import torch

from .common import CACHE

SEQ = 512


def _wikitext(split):
    from datasets import load_dataset
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=split)
    return "\n\n".join(ds["text"])


def _dolly():
    from datasets import load_dataset
    ds = load_dataset("databricks/databricks-dolly-15k", split="train")
    idx = list(range(len(ds)))
    random.Random(0).shuffle(idx)
    return ds, idx


def dolly_splits():
    """Fixed split of Dolly indices: calib pool, proxy pool, test pool."""
    ds, idx = _dolly()
    return ds, idx[:3000], idx[3000:6000], idx[6000:]


def chat_text(tok, ex):
    user = ex["instruction"] + (("\n\n" + ex["context"]) if ex.get("context") else "")
    msgs = [{"role": "user", "content": user}, {"role": "assistant", "content": ex["response"]}]
    return tok.apply_chat_template(msgs, tokenize=False)


def _chunks(ids, n, seq=SEQ):
    out = []
    for i in range(n):
        s = i * seq
        if s + seq > len(ids):
            break
        out.append(ids[s:s + seq])
    return torch.tensor(out, dtype=torch.long)


def _chat_stream(tok, ds, pool, n_tokens):
    ids = []
    for i in pool:
        ids += tok(chat_text(tok, ds[i]), add_special_tokens=False)["input_ids"]
        if len(ids) >= n_tokens:
            break
    return ids


def calibration_set(tok, n_wiki=32, n_chat=32):
    """64 x 512 tokens: WikiText-2 train + Dolly chat (calibration pool)."""
    path = CACHE / f"calib_{n_wiki}_{n_chat}.pt"
    if path.exists():
        return torch.load(path)
    wiki = tok(_wikitext("train"), add_special_tokens=False)["input_ids"]
    random.Random(1).shuffle(starts := list(range(0, len(wiki) - SEQ, SEQ)))
    w = torch.tensor([wiki[s:s + SEQ] for s in starts[:n_wiki]], dtype=torch.long)
    ds, calib_pool, _, _ = dolly_splits()
    c = _chunks(_chat_stream(tok, ds, calib_pool, n_chat * SEQ), n_chat)
    x = torch.cat([w, c])
    torch.save(x, path)
    return x


def proxy_set(tok, n_wiki=8, n_chat=8):
    """16 x 512 tokens: WikiText-2 validation + Dolly chat (proxy pool). Used to steer bit allocation."""
    path = CACHE / f"proxy_{n_wiki}_{n_chat}.pt"
    if path.exists():
        return torch.load(path)
    wiki = tok(_wikitext("validation"), add_special_tokens=False)["input_ids"]
    w = _chunks(wiki, n_wiki)
    ds, _, proxy_pool, _ = dolly_splits()
    c = _chunks(_chat_stream(tok, ds, proxy_pool, n_chat * SEQ), n_chat)
    x = torch.cat([w, c])
    torch.save(x, path)
    return x


def chat_test_set(tok, n=16):
    """16 x 512 tokens of held-out Dolly chat (test pool) for teacher-forced top-1/KL on the gate."""
    path = CACHE / f"chattest_{n}.pt"
    if path.exists():
        return torch.load(path)
    ds, _, _, test_pool = dolly_splits()
    x = _chunks(_chat_stream(tok, ds, test_pool[1000:], n * SEQ), n)
    torch.save(x, path)
    return x


def wikitext_test_ids(tok):
    path = CACHE / "wikitext2_test_ids.pt"
    if path.exists():
        return torch.load(path)
    ids = torch.tensor(tok(_wikitext("test"), add_special_tokens=False)["input_ids"], dtype=torch.long)
    torch.save(ids, path)
    return ids


def dolly_test_examples(n=300):
    """300 Dolly test examples, stratified over 4 categories (open_qa, closed_qa, summarization, brainstorming)."""
    ds, _, _, test_pool = dolly_splits()
    cats = ["open_qa", "closed_qa", "summarization", "brainstorming"]
    per = n // len(cats)
    out, cnt = [], {c: 0 for c in cats}
    for i in test_pool[:1000]:
        ex = ds[i]
        c = ex["category"]
        if c in cnt and cnt[c] < per and len(ex["context"]) < 1500:
            out.append({"id": int(i), **ex})
            cnt[c] += 1
    return out
