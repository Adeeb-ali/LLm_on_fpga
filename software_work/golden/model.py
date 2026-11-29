"""TinyChat-Z2 golden model: SmolLM2-135M-Instruct in the exact integer arithmetic of the hardware.

    gm = GoldenModel()                       # loads quant/final/weights_final.pt
    cache = gm.new_cache()
    logits = gm.forward(ids, cache)          # ids: 1-D LongTensor; appends to cache; returns V-format logits [T, 49152]

Prefill (many tokens) and decode (one token) use the same per-token arithmetic, so feeding a
sequence at once or token by token gives identical bits.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch

from golden import fixedpoint as fx
from tinyllm.common import QUANT_DIR, matrix_names

N_LAYERS, D, H, KVH, HD, FF, VOCAB = 30, 576, 9, 3, 64, 1536, 49152
MAX_POS = 8192


class KVCache:
    def __init__(self):
        self.layers = [None] * N_LAYERS     # (kc, km, ke, vc, vm, ve) each [Tk, 3, (64)]
        self.n = 0


class GoldenModel:
    def __init__(self, path=QUANT_DIR / "final" / "weights_final.pt", n_pos=4096):
        w = torch.load(path)
        self.config = w["config"]
        self.mats = {n: fx.QMatrix(m["codes"], m["scales_bf16"], m["bits"]) for n, m in w["matrices"].items()}
        assert list(self.mats) == matrix_names()
        self.emb_c = w["embed_codes"].to(fx.I64)                                  # [V, 576]
        self.emb_m, self.emb_E = fx.bf16_split(w["embed_scales"].to(torch.bfloat16))  # [V]
        q = lambda t: torch.floor(t.double() * (1 << fx.F_W) + 0.5).to(fx.I64)
        self.norm_in = [q(w["norms"][l]["input_layernorm"]) for l in range(N_LAYERS)]
        self.norm_post = [q(w["norms"][l]["post_attention_layernorm"]) for l in range(N_LAYERS)]
        self.norm_final = q(w["final_norm"])
        self.n_pos = n_pos
        self.refresh_tables()

    def refresh_tables(self):
        """Rebuild tables that depend on the switches (call after changing fx.SW)."""
        self.cos, self.sin = fx.rope_table(self.n_pos)

    def new_cache(self):
        return KVCache()

    def embed(self, ids):
        c = self.emb_c[ids]
        return fx.rsr(c * self.emb_m[ids].unsqueeze(1), (120 - self.emb_E[ids]).unsqueeze(1))

    def _lin(self, x, name, group=32):
        xc, xm, xe = fx.act_quant(x, group)
        return fx.gemv(xc, xm, xe, self.mats[name])

    @torch.no_grad()
    def forward(self, ids, cache: KVCache, return_hidden=False, trace=None):
        """trace: optional dict that receives the intermediate tensors of layer 0 and the output."""
        T = len(ids)
        pos = torch.arange(cache.n, cache.n + T)
        cos, sin = self.cos[pos], self.sin[pos]
        h = self.embed(ids)
        if trace is not None:
            trace["embed"] = h.clone()
        for l in range(N_LAYERS):
            p = f"L{l:02d}."
            x = fx.rmsnorm(h, self.norm_in[l])
            q = self._lin(x, p + "q_proj").reshape(T, H, HD)
            k = self._lin(x, p + "k_proj").reshape(T, KVH, HD)
            v = self._lin(x, p + "v_proj").reshape(T, KVH, HD)
            q, k = fx.rope(q, cos, sin), fx.rope(k, cos, sin)
            kc, km, ke = fx.act_quant(k, HD)                 # one scale per head vector
            vc, vm, ve = fx.act_quant(v, HD)
            km, ke, vm, ve = km[..., 0], ke[..., 0], vm[..., 0], ve[..., 0]
            if cache.layers[l] is not None:
                old = cache.layers[l]
                kc, km, ke, vc, vm, ve = (torch.cat([a, b]) for a, b in zip(old, (kc, km, ke, vc, vm, ve)))
            cache.layers[l] = (kc, km, ke, vc, vm, ve)
            a = fx.attention(q, kc, km, ke, vc, vm, ve, pos)
            y = self._lin(a, p + "o_proj")
            if trace is not None and l == 0:
                trace.update(x_attn=x, q=q, k=k, v=v, attn=a, o=y)
            h = fx.sat32(h + y, "sat_residual")
            x = fx.rmsnorm(h, self.norm_post[l])
            g = self._lin(x, p + "gate_proj")
            u = self._lin(x, p + "up_proj")
            m = fx.silu_mul(g, u)
            y = self._lin(m, p + "down_proj")
            if trace is not None and l == 0:
                trace.update(x_mlp=x, gate=g, up=u, act=m, down=y)
            h = fx.sat32(h + y, "sat_residual")
        cache.n += T
        x = fx.rmsnorm(h, self.norm_final)
        logits = self._lin(x, "lm_head")
        if trace is not None:
            trace.update(final_norm=x, logits=logits)
        return (logits, h) if return_hidden else logits


def to_float(logits):
    return logits.double() / (1 << fx.F_V)


def topk(logits, k=40):
    """Hardware top-k: largest logit first, ties broken by the lower token id."""
    vals, idx = torch.sort(logits, descending=True, stable=True)
    return idx[..., :k], vals[..., :k]
