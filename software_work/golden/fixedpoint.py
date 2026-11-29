"""TinyChat-Z2 bit-exact arithmetic: every operation the hardware performs, in integers.

All values are int64 torch tensors holding fixed-point numbers. The C golden model (golden/c/)
and the HLS IP must reproduce these functions bit for bit. Full description: docs/fixed_point_spec.md.

Formats
  V   vectors (residual, GEMV outputs, q/k/v, norm outputs)  int32, 14 fraction bits (Q17.14)
  A   GEMV accumulator                                         int48, 22 fraction bits
  W   RMSNorm weights                                          int32, 24 fraction bits
  S   attention scores                                         int32, 16 fraction bits
  P   softmax probabilities                                    uint25, 24 fraction bits
  scale  every group scale (weights, activations, KV, embeddings) is a bf16 number,
         kept as (m, e): 8-bit mantissa m in [128,255] and exponent; value in V units = m * 2^e

Rounding: rsr(x, s) = (x + 2^(s-1)) >> s  (round half up, arithmetic shift); s <= 0 means x << -s.
"""
import math

import torch

I64 = torch.int64
F_V, F_A, F_W, F_S, F_P = 14, 22, 24, 16, 24
VMAX = (1 << 31) - 1
VMIN = -(1 << 31)
HEAD_DIM = 64

# switches: True = hardware approximation (the default); False = exact math (for error budgeting)
SW = {"rsqrt_lut": True, "rope_lut": True, "silu_lut": True, "exp_lut": True, "recip": True, "q_int8": False}
STATS = {"sat_residual": 0, "sat_gemv": 0, "sat_silu": 0, "acc_max_bits": 0}


# ----------------------------------------------------------------------------- primitives
def rsr(x, s):
    """Round-half-up right shift by s (s may be a tensor; s <= 0 is an exact left shift)."""
    if isinstance(s, int):
        if s > 0:
            return (x + (1 << (s - 1))) >> s
        return x << (-s)
    s = s.to(I64)
    pos = s.clamp(0, 62)
    neg = (-s).clamp(min=0)
    half = torch.where(pos > 0, torch.ones_like(pos) << (pos - 1).clamp(min=0), torch.zeros_like(pos))
    return torch.where(s > 0, (x + half) >> pos, x << neg)


def bitlength(x):
    """Number of bits of a non-negative int64 tensor (0 -> 0)."""
    b = torch.zeros_like(x)
    for k in range(63):
        b += ((x >> k) > 0).to(I64)
    return b


def sat32(x, key=None):
    if key is not None:
        STATS[key] += int(((x > VMAX) | (x < VMIN)).sum())
    return x.clamp(VMIN, VMAX)


# ----------------------------------------------------------------------------- bf16 scales
def bf16_split(s: torch.Tensor):
    """bf16 tensor -> (mantissa m in [128,255], biased exponent E); value = m * 2^(E-134)."""
    bits = s.to(torch.bfloat16).view(torch.int16).to(I64) & 0xFFFF
    E = (bits >> 7) & 0xFF
    m = (bits & 0x7F) | 0x80
    assert (E > 0).all() and (E < 255).all(), "zero/denormal/inf scale"
    return m, E


# reciprocal table for activation quantization: R[m] = round(2^22 / m), m = 128..255
RECIP_Q = torch.tensor([0] * 128 + [int(math.floor((1 << 22) / m + 0.5)) for m in range(128, 256)], dtype=I64)


def act_quant(x, group):
    """INT8 symmetric quantization, one bf16 scale per group (last dim).

    scale (m, e): smallest m*2^e (m in [128,255]) with m*2^e >= max|x| / 127   (V units)
    codes: c = clamp(rsr(x * R[m], 22 + e), -127, 127)
    Returns codes [..., N], m [..., N/group], e [..., N/group].
    """
    shp = x.shape
    xg = x.reshape(*shp[:-1], shp[-1] // group, group)
    M = xg.abs().amax(-1)
    zero = M == 0
    M = torch.where(zero, torch.ones_like(M), M)
    e = bitlength(M) - 15

    def mant(e):
        num = torch.where(e >= 0, M, M << (-e).clamp(min=0))
        den = 127 << e.clamp(min=0)
        return (num + den - 1) // den                       # ceil

    m = mant(e)
    big = m > 255
    e = torch.where(big, e + 1, e)
    m = torch.where(big, mant(e), m)
    assert ((m >= 128) & (m <= 255)).all()
    c = rsr(xg * RECIP_Q[m].unsqueeze(-1), (22 + e).unsqueeze(-1)).clamp(-127, 127)
    c = torch.where(zero.unsqueeze(-1), torch.zeros_like(c), c)
    return c.reshape(shp), m, e


def dequant(c, m, e, group):
    """Codes + scale -> V format (exact, used by the reference only)."""
    shp = c.shape
    cg = c.reshape(*shp[:-1], shp[-1] // group, group)
    return (cg * (m << e.clamp(min=0)).unsqueeze(-1) >> (-e).clamp(min=0).unsqueeze(-1)).reshape(shp)


# ----------------------------------------------------------------------------- GEMV
class QMatrix:
    """One weight matrix in hardware form: int codes [O, N] and bf16 scales per (row, group of 32)."""

    def __init__(self, codes, scales_bf16, bits):
        self.O, self.N = codes.shape
        self.G = self.N // 32
        self.bits = bits
        self.codes = codes.to(torch.int8)
        self.m, self.E = bf16_split(scales_bf16)                       # [O, G]
        # float tensors used for the exact fast path
        self.wg = codes.float().reshape(self.O, self.G, 32).permute(1, 2, 0).contiguous()   # [G, 32, O]
        self.wf = (self.m.double() * torch.pow(2.0, (self.E - 63).double())).t().unsqueeze(1).contiguous()  # [G,1,O]


def gemv(xc, xm, xe, W: QMatrix, o_chunk=4096):
    """y = W x for T input vectors (rows of xc). Output V format (int64, saturated to int32).

    Per output row j and group g:   S = sum_32 wcode * xcode              (integer, <= 20 bits)
                                     t = S * mw * ma                       (<= 36 bits)
                                     acc += rsr(t, 126 - Ew - ea)          (A format, 48 bits)
    y = sat32(rsr(acc, F_A - F_V)).
    Computed with float32/float64 tensors whose every intermediate is an exactly-representable
    integer, so the result is identical to the integer definition above.
    """
    T = xc.shape[0]
    G = W.G
    xg = xc.float().reshape(T, G, 32).permute(1, 0, 2).contiguous()        # [G, T, 32]
    af = (xm.double() * torch.pow(2.0, (xe - 63).double())).t().unsqueeze(-1)  # [G, T, 1]
    out = []
    for o0 in range(0, W.O, o_chunk):
        S = torch.bmm(xg, W.wg[:, :, o0:o0 + o_chunk]).double()            # exact (< 2^24)
        P = S * W.wf[:, :, o0:o0 + o_chunk] * af                           # exact (< 2^52)
        acc = torch.floor(P + 0.5).sum(0)                                  # exact integer sum
        amax = acc.abs().max().item()
        if amax > 0:
            STATS["acc_max_bits"] = max(STATS["acc_max_bits"], int(math.log2(amax)) + 2)
        out.append(torch.floor(acc / (1 << (F_A - F_V)) + 0.5).to(I64))
    return sat32(torch.cat(out, -1), "sat_gemv")


def gemv_int(xc, xm, xe, W: QMatrix):
    """Pure-integer reference of gemv() (slow; used to prove the fast path is exact)."""
    T = xc.shape[0]
    xg = xc.to(I64).reshape(T, 1, W.G, 32)
    wc = W.codes.to(I64).reshape(1, W.O, W.G, 32)
    S = (xg * wc).sum(-1)                                                  # [T, O, G]
    t = S * W.m.unsqueeze(0) * xm.unsqueeze(1)
    acc = rsr(t, 126 - W.E.unsqueeze(0) - xe.unsqueeze(1)).sum(-1)
    return sat32(rsr(acc, F_A - F_V))


# ----------------------------------------------------------------------------- RMSNorm
EPS_INT = int(round(576 * 1e-5 * (1 << 16)))      # eps * 576 in sum-of-squares units (2^-16)
RSQRT_LUT = torch.tensor([0] * 64 + [int(math.floor((1 << 23) / math.sqrt((i + 0.5) / 256) + 0.5))
                                     for i in range(64, 256)], dtype=I64)


def rmsnorm(h, w_int):
    """x = h * w / rms(h).  h: V [T, 576], w_int: W format [576].

    ss  = sum(rsr(h,6)^2) + EPS_INT            (2^-16 units, < 2^60)
    ss  = mant * 2^k, k even, mant in [2^30, 2^32)
    y0  = RSQRT_LUT[mant >> 24]                 (Q1.23, 192 entries)
    y1  = Newton step:  y0 * (3 - mant*y0^2) / 2
    inv = 24 * y1 * 2^-(31 + k/2)               (sqrt(576) = 24 folds the mean)
    x   = rsr(rsr(h * w, 24) * 24 * y1, 31 + k/2)
    """
    hs = rsr(h, 6)
    ss = (hs * hs).sum(-1) + EPS_INT
    b = bitlength(ss)
    k = b - 32
    k = torch.where(k % 2 == 0, k, k + 1)
    mant = torch.where(k >= 0, ss >> k.clamp(min=0), ss << (-k).clamp(min=0))
    if SW["rsqrt_lut"]:
        y0 = RSQRT_LUT[mant >> 24]
        t = (mant * y0) >> 32
        t2 = (t * y0) >> 23
        y1 = (y0 * ((3 << 23) - t2)) >> 24
    else:
        y1 = torch.floor((1 << 23) / torch.sqrt(mant.double() / 2.0 ** 32) + 0.5).to(I64)
    g = rsr(h * w_int, F_W)
    return rsr(g * (24 * y1).unsqueeze(-1), (31 + k // 2).unsqueeze(-1))


# ----------------------------------------------------------------------------- RoPE
ROPE_THETA = 100000.0
INV_FREQ = [ROPE_THETA ** (-2 * i / HEAD_DIM) for i in range(HEAD_DIM // 2)]
PHASE_STEP = torch.tensor([int(math.floor(f / (2 * math.pi) * 2 ** 32 + 0.5)) % (1 << 32) for f in INV_FREQ], dtype=I64)
SIN_LUT = torch.tensor([int(math.floor(math.sin(k * math.pi / 2 / 1024) * 65536 + 0.5)) for k in range(1025)] + [65536],
                       dtype=I64)


def _sin_q(r):
    """sin of a first-quadrant angle r (30-bit fraction of a quarter turn), Q16, linear interpolation."""
    idx = r >> 20
    fr = (r >> 10) & 1023
    a = SIN_LUT[idx]
    return a + (((SIN_LUT[idx + 1] - a) * fr + 512) >> 10)


def rope_table(n_pos):
    """cos, sin [n_pos, 32] in Q16 (int64)."""
    p = torch.arange(n_pos, dtype=I64).unsqueeze(1)
    if not SW["rope_lut"]:
        ang = p.double() * torch.tensor(INV_FREQ, dtype=torch.float64)
        return (torch.floor(torch.cos(ang) * 65536 + 0.5).to(I64), torch.floor(torch.sin(ang) * 65536 + 0.5).to(I64))
    phase = (p * PHASE_STEP) & 0xFFFFFFFF
    quad = phase >> 30
    r = phase & ((1 << 30) - 1)
    sr, cr = _sin_q(r), _sin_q((1 << 30) - r)
    sin = torch.stack([sr, cr, -sr, -cr], -1).gather(-1, quad.unsqueeze(-1)).squeeze(-1)
    cos = torch.stack([cr, -sr, -cr, sr], -1).gather(-1, quad.unsqueeze(-1)).squeeze(-1)
    return cos, sin


def rope(x, cos, sin):
    """x: V [T, H, 64]; cos/sin: Q16 [T, 32]. Pairs (i, i+32) as in HF Llama (rotate_half)."""
    x1, x2 = x[..., :32], x[..., 32:]
    c, s = cos.unsqueeze(1), sin.unsqueeze(1)
    return torch.cat([rsr(x1 * c - x2 * s, 16), rsr(x2 * c + x1 * s, 16)], -1)


# ----------------------------------------------------------------------------- SiLU * up
SIG_LUT = torch.tensor([int(math.floor(65536 / (1 + math.exp(-(-16 + j / 64))) + 0.5)) for j in range(2049)] + [65536],
                       dtype=I64)


def silu_mul(g, u):
    """a = silu(g) * u.  sigmoid by a 2049-entry table over [-16, 16) (step 1/64) + linear interpolation."""
    if SW["silu_lut"]:
        z = g + (16 << F_V)
        zc = z.clamp(0, (32 << F_V) - 1)
        idx, fr = zc >> 8, zc & 255
        a = SIG_LUT[idx]
        sig = a + (((SIG_LUT[idx + 1] - a) * fr + 128) >> 8)
        sig = torch.where(z < 0, torch.zeros_like(sig), torch.where(z >= (32 << F_V), torch.full_like(sig, 65536), sig))
    else:
        sig = torch.floor(torch.sigmoid(g.double() / (1 << F_V)) * 65536 + 0.5).to(I64)
    silu = rsr(g * sig, 16)
    return sat32(rsr(silu * u, F_V), "sat_silu")


# ----------------------------------------------------------------------------- attention
D_MIN = -(32 << F_S)
L2E = int(math.floor(math.log2(math.e) * (1 << 30) + 0.5))
EXP2_LUT = torch.tensor([int(math.floor(2 ** (j / 256) * (1 << 23) + 0.5)) for j in range(257)], dtype=I64)


def exp_neg(d):
    """exp(d) for d <= 0 in S format -> P format (Q24).  2^(d*log2 e): integer part shifts, fraction by table."""
    if not SW["exp_lut"]:
        return torch.floor(torch.exp(d.double() / (1 << F_S)) * (1 << F_P) + 0.5).to(I64)
    z = rsr(d * L2E, 30)                      # log2 domain, 16 fraction bits, <= 0
    n = z >> 16                               # floor
    f = z & 0xFFFF
    idx, fr = f >> 8, f & 255
    a = EXP2_LUT[idx]
    e2 = a + (((EXP2_LUT[idx + 1] - a) * fr + 128) >> 8)    # 2^f in Q23
    return rsr(e2, -n - 1)                    # * 2^(n+1)  -> Q24


def attention(q, kc, km, ke, vc, vm, ve, q_pos, n_rep=3):
    """Causal GQA attention for query rows at positions q_pos over the KV cache [0, Tk).

    q : V [T, 9, 64] (after RoPE);  kc/vc: INT8 codes [Tk, 3, 64];  km/ke, vm/ve: scales [Tk, 3]
    score = rsr(q.kcode * mk, 15 - ek)                         (S format; includes 1/sqrt(64))
    p     = exp(score - max)                                   (P format, two-pass softmax)
    w     = rsr(p * mv, 8 - ev);   acc = sum w * vcode
    out   = rsr(acc * r, bl + 7),  r = round(2^(bl+15) / l),  l = sum p,  bl = bitlength(l)
    """
    T, H, D = q.shape
    Tk = kc.shape[0]
    kvh = torch.arange(H) // n_rep
    kcf = kc.double()[:, kvh].permute(1, 2, 0)                  # [H, 64, Tk]
    if SW["q_int8"]:
        qc, qm, qe = act_quant(q, HEAD_DIM)
        qm, qe = qm[..., 0], qe[..., 0]
        dot = torch.bmm(qc.double().permute(1, 0, 2), kcf).to(I64)          # [H, T, Tk]
        score = rsr(dot * qm.t().unsqueeze(-1) * km[:, kvh].t().unsqueeze(1),
                    15 - qe.t().unsqueeze(-1) - ke[:, kvh].t().unsqueeze(1))
    else:
        dot = torch.bmm(q.double().permute(1, 0, 2), kcf).to(I64)           # exact (< 2^53)
        score = rsr(dot * km[:, kvh].t().unsqueeze(1), (15 - ke[:, kvh].t()).unsqueeze(1))
    mask = torch.arange(Tk).unsqueeze(0) <= q_pos.unsqueeze(1)                # [T, Tk]
    score = torch.where(mask.unsqueeze(0), score, torch.full_like(score, -(1 << 40)))
    mx = score.amax(-1, keepdim=True)
    d = (score - mx).clamp(min=D_MIN)                                         # exp(-32) -> 0 in Q24 anyway
    p = torch.where(mask.unsqueeze(0), exp_neg(d), torch.zeros_like(score))
    l = p.sum(-1)                                                              # [H, T]
    w = rsr(p * vm[:, kvh].t().unsqueeze(1), (8 - ve[:, kvh].t()).unsqueeze(1))
    acc = torch.bmm(w.double(), vc.double()[:, kvh].permute(1, 0, 2)).to(I64)  # [H, T, 64] exact
    if SW["recip"]:
        bl = bitlength(l)
        r = ((torch.ones_like(l) << (bl + 15)) + (l >> 1)) // l
        out = rsr(acc * r.unsqueeze(-1), (bl + 7).unsqueeze(-1))
    else:
        out = torch.floor(acc.double() * 256 / l.double().unsqueeze(-1) + 0.5).to(I64)
    return out.permute(1, 0, 2).reshape(T, H * D)
