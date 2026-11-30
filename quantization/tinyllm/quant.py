"""Fake quantization that follows the TinyChat-Z2 hardware formats.

Weights      : INT8 or INT4 per matrix, symmetric, group of 32 along the input dim, bf16 scale per group
Activations  : INT8, symmetric, dynamic, group of 32 along the hidden dim (input of every GEMV)
KV cache     : INT8, one scale per head vector (64 values); K is quantized after RoPE
Embeddings   : INT8, one scale per row (lookup table)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

GROUP = 32
QMAX = {8: 127, 4: 7}
BITS_PER_WEIGHT = {8: 8.5, 4: 4.5, 32: 32.0}   # incl. one bf16 scale per 32 weights


def _bf16(x: torch.Tensor) -> torch.Tensor:
    return x.to(torch.bfloat16).to(torch.float32)


def group_scales(w: torch.Tensor, bits: int, group: int = GROUP) -> torch.Tensor:
    """bf16 scale for each (row, group) of a weight matrix [out, in]."""
    out_f, in_f = w.shape
    g = w.reshape(out_f, in_f // group, group)
    s = g.abs().amax(dim=-1) / QMAX[bits]
    s = _bf16(s)
    return torch.where(s == 0, torch.ones_like(s), s)


def quant_with_scales(w: torch.Tensor, s: torch.Tensor, bits: int, group: int = GROUP):
    """Return (integer codes, dequantized weight) given per-group scales."""
    out_f, in_f = w.shape
    q = torch.clamp(torch.round(w.reshape(out_f, in_f // group, group) / s.unsqueeze(-1)),
                    -QMAX[bits] - 1, QMAX[bits])
    return q.reshape(out_f, in_f), (q * s.unsqueeze(-1)).reshape(out_f, in_f)


def rtn_quant(w: torch.Tensor, bits: int, group: int = GROUP):
    """Round-to-nearest. Returns (int codes, scales, dequantized weight)."""
    s = group_scales(w, bits, group)
    q, dq = quant_with_scales(w, s, bits, group)
    return q, s, dq


def act_quant(x: torch.Tensor, group: int = GROUP) -> torch.Tensor:
    """Dynamic INT8 symmetric fake-quant, one scale per group of 32 along the last dim."""
    shp = x.shape
    g = x.reshape(*shp[:-1], shp[-1] // group, group)
    s = g.abs().amax(dim=-1, keepdim=True) / 127.0
    s = torch.where(s == 0, torch.ones_like(s), s)
    return (torch.clamp(torch.round(g / s), -128, 127) * s).reshape(shp)


def head_vec_quant(x: torch.Tensor, head_dim: int = 64) -> torch.Tensor:
    """INT8, one scale per head vector (last dim = head_dim)."""
    shp = x.shape
    g = x.reshape(*shp[:-1], shp[-1] // head_dim, head_dim)
    s = g.abs().amax(dim=-1, keepdim=True) / 127.0
    s = torch.where(s == 0, torch.ones_like(s), s)
    return (torch.clamp(torch.round(g / s), -128, 127) * s).reshape(shp)


class QLinear(nn.Module):
    """A linear layer that holds FP32, INT8 and INT4 versions of its weight and can switch between them.

    mode: 32 (FP32 weight), 8 or 4.
    act_q: quantize the input to INT8 (group 32), as the hardware does.
    v_out: this is v_proj -> quantize its output per head vector (V goes into the INT8 KV cache).
    """

    def __init__(self, lin: nn.Linear, v_out: bool = False):
        super().__init__()
        self.in_features, self.out_features = lin.in_features, lin.out_features
        self.register_buffer("w32", lin.weight.detach().clone())
        self.bias = None if lin.bias is None else nn.Parameter(lin.bias.detach().clone(), requires_grad=False)
        self.w8 = None
        self.w4 = None
        self.mode = 32
        self.act_q = False
        self.kv_q = False
        self.v_out = v_out

    @property
    def weight(self):
        return {32: self.w32, 8: self.w8, 4: self.w4}[self.mode]

    def forward(self, x):
        if self.act_q:
            x = act_quant(x)
        y = F.linear(x, self.weight, self.bias)
        if self.v_out and self.kv_q:
            y = head_vec_quant(y)
        return y


# ---------------------------------------------------------------- model-level helpers

_KV_STATE = {"on": False}


def _install_k_quant_patch():
    """Quantize K after RoPE (what the KV cache stores) by wrapping apply_rotary_pos_emb."""
    from transformers.models.llama import modeling_llama as ml
    if getattr(ml, "_tq_patched", False):
        return
    orig = ml.apply_rotary_pos_emb

    def patched(q, k, *args, **kwargs):
        q_e, k_e = orig(q, k, *args, **kwargs)
        if _KV_STATE["on"]:
            k_e = head_vec_quant(k_e)
        return q_e, k_e

    ml.apply_rotary_pos_emb = patched
    ml._tq_patched = True


def wrap_model(model, names):
    """Replace every streamed matrix with a QLinear (FP32 mode). Returns {name: QLinear}."""
    from .common import get_linear, set_linear
    _install_k_quant_patch()
    q = {}
    for n in names:
        lin = get_linear(model, n)
        if isinstance(lin, QLinear):
            q[n] = lin
            continue
        ql = QLinear(lin, v_out=n.endswith("v_proj"))
        set_linear(model, n, ql)
        q[n] = ql
    model._tq_embed32 = model.model.embed_tokens.weight.detach().clone()
    return q


def set_embed_int8(model, on: bool):
    """INT8 per-row embedding table (what the board stores)."""
    w = model._tq_embed32
    if on:
        s = w.abs().amax(dim=1, keepdim=True) / 127.0
        s = torch.where(s == 0, torch.ones_like(s), s)
        w = torch.clamp(torch.round(w / s), -128, 127) * s
    model.model.embed_tokens.weight.data.copy_(w)


def configure(model, qlins, bit_map, act_q=True, kv_q=True, embed_q=True):
    """bit_map: {name: 32|8|4}. Sets every QLinear's weight mode and the activation/KV/embedding quant."""
    for n, ql in qlins.items():
        ql.mode = int(bit_map.get(n, 32))
        ql.act_q = act_q
        ql.kv_q = kv_q
    _KV_STATE["on"] = kv_q
    set_embed_int8(model, embed_q)


def fp32_config(model, qlins):
    configure(model, qlins, {}, act_q=False, kv_q=False, embed_q=False)


def bytes_per_token(bit_map, qlins):
    """Weight bytes streamed per generated token (all 211 matrices, scales included)."""
    tot = 0.0
    for n, ql in qlins.items():
        b = int(bit_map.get(n, 32))
        tot += ql.in_features * ql.out_features * BITS_PER_WEIGHT[b] / 8
    return tot
