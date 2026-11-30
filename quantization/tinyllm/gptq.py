"""GPTQ (error-compensating rounding) with the hardware format: symmetric, group 32, bf16 scale per group.

Layers are processed in order; each layer's Hessian is collected with all earlier layers already
quantized and with INT8 activation quantization on, so GPTQ sees the inputs the hardware will see.
"""
import torch

from .quant import GROUP, QMAX, _bf16


def gptq_matrix(W, H, bits, group=GROUP, block=128, percdamp=0.01):
    W = W.clone().float()
    H = H.clone()
    cols = W.shape[1]
    dead = torch.diag(H) == 0
    H[dead, dead] = 1
    W[:, dead] = 0
    H += percdamp * torch.mean(torch.diag(H)) * torch.eye(cols)
    L = torch.linalg.cholesky(H)
    Hinv = torch.cholesky_inverse(L)
    Hinv = torch.linalg.cholesky(Hinv, upper=True)

    Q = torch.zeros_like(W)
    S = torch.zeros(W.shape[0], cols // group)
    qmax = QMAX[bits]
    for i1 in range(0, cols, block):
        i2 = min(i1 + block, cols)
        W1 = W[:, i1:i2].clone()
        Q1 = torch.zeros_like(W1)
        E1 = torch.zeros_like(W1)
        Hi = Hinv[i1:i2, i1:i2]
        s = None
        for i in range(i2 - i1):
            if (i1 + i) % group == 0:
                s = _bf16(W1[:, i:i + group].abs().amax(dim=1) / qmax)
                s = torch.where(s == 0, torch.ones_like(s), s)
                S[:, (i1 + i) // group] = s
            w = W1[:, i]
            q = torch.clamp(torch.round(w / s), -qmax - 1, qmax) * s
            Q1[:, i] = q
            err = (w - q) / Hi[i, i]
            W1[:, i:] -= err.unsqueeze(1) @ Hi[i, i:].unsqueeze(0)
            E1[:, i] = err
        Q[:, i1:i2] = Q1
        W[:, i2:] -= E1 @ Hinv[i1:i2, i2:]
    return Q, S


class _Stop(Exception):
    pass


@torch.no_grad()
def run_gptq(model, qlins, calib, bits=4, bs=8, log=print):
    """Quantize every QLinear with GPTQ at `bits`. Returns {name: (dequantized weight, scales)}.

    Uses the QLinear objects: while collecting layer l, layers < l run in `bits` mode with act quant.
    """
    from .quant import configure
    names = list(qlins.keys())
    n_layers = len(model.model.layers)
    out = {}
    bit_map = {n: 32 for n in names}

    def collect(target_names, stop_module):
        Hs = {n: torch.zeros(qlins[n].in_features, qlins[n].in_features) for n in target_names}
        cnt = {n: 0 for n in target_names}
        hooks = []
        for n in target_names:
            def hook(mod, inp, n=n):
                from .quant import act_quant
                x = inp[0]
                x = act_quant(x) if mod.act_q else x
                x = x.reshape(-1, x.shape[-1]).float()
                m = x.shape[0]
                Hs[n] *= cnt[n] / (cnt[n] + m)
                cnt[n] += m
                x = x * (2.0 / cnt[n]) ** 0.5
                Hs[n] += x.t() @ x
            hooks.append(qlins[n].register_forward_pre_hook(hook))

        def stop(*_):
            raise _Stop()
        if stop_module is not None:
            hooks.append(stop_module.register_forward_hook(stop))
        for i in range(0, len(calib), bs):
            try:
                model(input_ids=calib[i:i + bs], use_cache=False)
            except _Stop:
                pass
        for h in hooks:
            h.remove()
        return Hs

    for l in range(n_layers):
        tgt = [n for n in names if n.startswith(f"L{l:02d}.")]
        configure(model, qlins, bit_map, act_q=True, kv_q=True, embed_q=True)
        Hs = collect(tgt, model.model.layers[l])
        for n in tgt:
            dq, s = gptq_matrix(qlins[n].w32, Hs[n], bits)
            out[n] = (dq, s)
            if bits == 4:
                qlins[n].w4 = dq
            else:
                qlins[n].w8 = dq
            bit_map[n] = bits
        log(f"GPTQ INT{bits}: layer {l + 1}/{n_layers} done")

    configure(model, qlins, bit_map, act_q=True, kv_q=True, embed_q=True)
    Hs = collect(["lm_head"], None)
    dq, s = gptq_matrix(qlins["lm_head"].w32, Hs["lm_head"], bits)
    out["lm_head"] = (dq, s)
    if bits == 4:
        qlins["lm_head"].w4 = dq
    else:
        qlins["lm_head"].w8 = dq
    log(f"GPTQ INT{bits}: lm_head done")
    return out
