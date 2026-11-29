"""AWQ-style per-input-channel scaling, folded into the preceding op (zero hardware cost).

Groups (s is a per-channel scale, W' = W * s, the input is divided by s upstream):
  input_layernorm.weight      /= s  -> q_proj, k_proj, v_proj columns *= s
  post_attention_layernorm.w  /= s  -> gate_proj, up_proj columns    *= s
  up_proj rows                /= s  -> down_proj columns             *= s
o_proj is skipped: its input comes from V repeated over 3 query heads (GQA), so its scale can't be
folded cleanly.

The transform is exact in FP32 (same outputs); it only changes how quantization error falls.
Alpha (s = mean|x|^alpha) is searched per group to minimise the INT4 output error.
"""
import torch

from .quant import act_quant, rtn_quant


@torch.no_grad()
def _collect_inputs(model, calib, bs=8, max_tokens=4096):
    """Per layer: input of q/k/v (normed), input of gate/up (normed), input of down_proj."""
    store = {}
    hooks = []
    for l, blk in enumerate(model.model.layers):
        for key, mod in (("qkv", blk.self_attn.q_proj), ("gu", blk.mlp.gate_proj), ("down", blk.mlp.down_proj)):
            def hook(m, inp, k=(l, key)):
                x = inp[0].reshape(-1, inp[0].shape[-1]).float()
                cur = store.get(k)
                if cur is None or cur.shape[0] < max_tokens:
                    store[k] = x if cur is None else torch.cat([cur, x])[:max_tokens]
            hooks.append(mod.register_forward_pre_hook(hook))
    for i in range(0, len(calib), bs):
        model(input_ids=calib[i:i + bs], use_cache=False)
        if all(v.shape[0] >= max_tokens for v in store.values()) and len(store) == 3 * len(model.model.layers):
            break
    for h in hooks:
        h.remove()
    return store


def _err(ws, x, s, bits):
    """Output MSE of the INT4 (RTN) matrices after scaling, with INT8 activations."""
    xs = act_quant(x / s)
    e = 0.0
    for w in ws:
        ref = x @ w.t()
        _, _, dq = rtn_quant(w * s, bits)
        e += ((xs @ dq.t() - ref) ** 2).mean().item()
    return e


@torch.no_grad()
def apply_awq(model, qlins, calib, bits=4, grid=11, log=print):
    """Apply AWQ scaling in place to the FP32 weights (QLinear.w32 and the norm/up weights)."""
    store = _collect_inputs(model, calib)
    alphas = {}
    for l, blk in enumerate(model.model.layers):
        p = f"L{l:02d}."
        groups = [
            ("qkv", [p + "q_proj", p + "k_proj", p + "v_proj"], blk.input_layernorm.weight, None),
            ("gu", [p + "gate_proj", p + "up_proj"], blk.post_attention_layernorm.weight, None),
            ("down", [p + "down_proj"], None, p + "up_proj"),
        ]
        for key, names, norm_w, prev_lin in groups:
            x = store[(l, key)]
            ws = [qlins[n].w32 for n in names]
            act = x.abs().mean(0).clamp(min=1e-5)
            best = (_err(ws, x, torch.ones_like(act), bits), 0.0, torch.ones_like(act))
            for k in range(1, grid):
                a = k / (grid - 1)
                s = act.pow(a)
                s = s / (s.max() * s.min()).sqrt()
                e = _err(ws, x, s, bits)
                if e < best[0]:
                    best = (e, a, s)
            _, a, s = best
            alphas[f"{p}{key}"] = a
            if a == 0.0:
                continue
            for n in names:
                qlins[n].w32.mul_(s.unsqueeze(0))
            if norm_w is not None:
                norm_w.div_(s)
            else:
                qlins[prev_lin].w32.div_(s.unsqueeze(1))
        log(f"AWQ: layer {l + 1}/{len(model.model.layers)} alphas "
            f"qkv={alphas[p + 'qkv']:.1f} gu={alphas[p + 'gu']:.1f} down={alphas[p + 'down']:.1f}")
    return alphas
