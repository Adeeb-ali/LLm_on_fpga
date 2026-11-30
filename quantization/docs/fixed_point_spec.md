# TinyChat-Z2 Fixed-Point Specification (v1, INT8 model)

This is the single source of truth for the hardware arithmetic. The Python golden model
(`golden/fixedpoint.py`, `golden/model.py`), the C golden model (`golden/c/golden.c`) and the HLS IP
must all produce **identical bits**. Tables are generated into `golden/c/tables.h` and must not be retyped.

## 1. Notation
- `rsr(x, s)` = `(x + 2^(s-1)) >> s` (round half up, arithmetic shift) for `s > 0`; `x << -s` for `s <= 0`. The shift is clamped to 62.
- `>>` with no rounding means floor (arithmetic shift).
- `sat32(x)` = clamp to [-2^31, 2^31 - 1].
- All intermediates fit in signed 64 bits. The widths below are the hardware minimums.

## 2. Number formats

| Name | Used for | Type | Fraction bits | Range |
|---|---|---|---|---|
| V | residual stream, GEMV outputs, q/k/v, norm outputs, attention output, SiLU×up | int32 | 14 | ±131072 (largest seen: 27,621) |
| A | GEMV accumulator | int48 | 22 | at most 38 bits used in real data |
| W | RMSNorm weights (AWQ-folded) | int32 | 24 | 4e-5 … 3.35 |
| S | attention scores (already divided by √64) | int32 | 16 | |
| P | softmax weights | uint25 | 24 | [0, 1] |
| Q16 | sin/cos, sigmoid | int18 | 16 | [-1, 1] |
| scale | every group scale | bf16 = (m, E) | — | m ∈ [128,255] (8-bit mantissa incl. hidden 1) |

**Scales.** A bf16 scale is stored as 16 bits (`E<<7 | m&0x7F`). For weights the real value is `m·2^(E-134)`.
Activation, KV and attention scales are produced by the hardware as `(m, e)` with value **in V units** `m·2^e`
(real value `m·2^(e-14)`, which is the bf16 number with `E = e + 120`).

## 3. Activation quantization `act_quant(x, group)`
Used before every GEMV (group 32) and for the K/V cache (group 64 = one head vector).
1. `M = max|x|` over the group; if `M = 0`, set `M = 1` and force every code to 0 (scale (130, -14)).
2. `e = bitlength(M) - 15`; `m = ceil(M / (127·2^e))` (for `e < 0`: `ceil((M << -e) / 127)`). If `m > 255`: `e += 1` and recompute. This gives m ∈ [128,255], the **smallest** bf16 scale ≥ M/127, so no code exceeds ±127.
3. `c = clamp(rsr(x · RECIP_Q[m], 22 + e), -127, 127)` with `RECIP_Q[m] = round(2^22 / m)` (128 entries, 16 bits).

## 4. GEMV `y = W·x` (all 211 matrices)
For output row `j`, group `g` (32 weights):
```
S   = Σ_{i<32} wcode[j,32g+i] · xcode[32g+i]              int21  (|S| ≤ 32·127·127)
t   = S · mw[j,g] · mx[g]                                   int37
acc += rsr(t, 126 - Ew[j,g] - ex[g])                        int48 (A format)
y[j] = sat32(rsr(acc, 8))                                    V format
```
- INT4 rows (M0 or other mixed configs) use the same formula with codes in [-8, 7].
- The shift `126 - Ew - ex` can be negative, which is a left shift. It is in about [-12, +30] for real data.
- There are no float operations in the loop. One shift-and-round per 32 MACs.

## 5. RMSNorm `x = h · w / rms(h)`
```
ss   = Σ rsr(h_i, 6)^2 + EPS_INT            EPS_INT = 377 = round(576·1e-5·2^16)      (units 2^-16, < 2^60)
k    = bitlength(ss) - 32;  if k odd: k += 1              (k even, may be negative)
mant = ss >> k   (k<0: ss << -k)                           mant ∈ [2^30, 2^32)
y0   = RSQRT_LUT[mant >> 24]                               192 entries (index 64..255), Q1.23 = round(2^23/√((i+0.5)/256))
t    = (mant·y0) >> 32 ;  t2 = (t·y0) >> 23
y1   = (y0 · (3·2^23 - t2)) >> 24                          one Newton step, rel. error ≈ 2^-19
x_i  = rsr( rsr(h_i · w_i, 24) · 24·y1 , 31 + k/2 )         (√576 = 24 folds the mean)
```

## 6. RoPE (θ = 100000, head_dim 64, pairs (i, i+32))
```
PHASE_STEP[i] = round(θ^(-2i/64) / 2π · 2^32)  (uint32, 32 entries)
phase = (pos · PHASE_STEP[i]) mod 2^32       quad = phase >> 30,  r = phase & (2^30-1)
sinq(r) = SIN_LUT[r>>20] + (((SIN_LUT[idx+1]-SIN_LUT[idx]) · ((r>>10)&1023) + 512) >> 10)
          SIN_LUT[k] = round(sin(k·π/2048)·2^16), k = 0..1024, plus SIN_LUT[1025] = 65536
sr = sinq(r), cr = sinq(2^30 - r)
sin = [sr, cr, -sr, -cr][quad],   cos = [cr, -sr, -cr, sr][quad]                     (Q16)
x'_i = rsr(x_i·cos - x_{i+32}·sin, 16),   x'_{i+32} = rsr(x_{i+32}·cos + x_i·sin, 16)
```
K is rotated **before** it is quantized into the cache. Q is not quantized (an INT8 Q raised KL by 20%).

## 7. SiLU(gate) × up
```
z = g + 16·2^14
sig = 0 if z < 0;  65536 if z ≥ 32·2^14;  else SIG_LUT[z>>8] + (((SIG_LUT[idx+1]-SIG_LUT[idx])·(z&255) + 128) >> 8)
      SIG_LUT[j] = round(2^16 · σ(-16 + j/64)), j = 0..2048, plus SIG_LUT[2049] = 65536
a = sat32( rsr( rsr(g·sig, 16) · u, 14 ) )
```

## 8. Attention (GQA: q head h uses KV head h/3), two-pass softmax
```
score_s = rsr( (Σ_64 q_i·kcode_s,i) · mk_s , 15 - ek_s )                S format, includes 1/8
mx      = max_s score_s                                                    (pass 1; scores kept in BRAM, ≤ 4 KB/head)
d       = max(score_s - mx, D_MIN)          D_MIN = -32·2^16
z = rsr(d · L2E, 30)   L2E = round(log2(e)·2^30) = 1549082005;  n = z >> 16,  f = z & 0xFFFF
e2 = EXP2_LUT[f>>8] + (((EXP2_LUT[idx+1]-EXP2_LUT[idx])·(f&255) + 128) >> 8)    EXP2_LUT[j] = round(2^(j/256)·2^23), 257 entries
p_s = rsr(e2, -n - 1)                                                       P format (Q24)
l   = Σ p_s ;  w_s = rsr(p_s · mv_s, 8 - ev_s) ;  acc_i = Σ_s w_s · vcode_s,i
bl  = bitlength(l);  r = (2^(bl+15) + (l>>1)) / l                           one integer divide per head per token
out_i = rsr(acc_i · r, bl + 7)                                              V format
```
Two-pass instead of online softmax: there are no rescale multiplies, the result is exactly reproducible, and the scores easily fit in BRAM at context ≤ 2048.

## 9. Embedding, residual, output
- Embedding row: INT8 codes plus one bf16 scale `(m, E)`: `h_i = rsr(c_i · m, 120 - E)`.
- Residual: `h = sat32(h + y)` after o_proj and after down_proj.
- Logits: V format int32, from the INT8 lm_head GEMV. **Top-k**: largest logit first; ties go to the lower token id. The board returns the top 40 (320 bytes).

## 10. Layer sequence (one token)
```
h = embed(id)
for l in 0..29:
    x = rmsnorm(h, norm[2l]);   xq = act_quant(x, 32)
    q, k, v = gemv(Wq,xq), gemv(Wk,xq), gemv(Wv,xq)
    q, k = rope(q, pos), rope(k, pos);   cache[l][pos] = act_quant(k, 64), act_quant(v, 64)
    a = attention(q, cache[l][0..pos]);  h = sat32(h + gemv(Wo, act_quant(a, 32)))
    x = rmsnorm(h, norm[2l+1]); xq = act_quant(x, 32)
    m = silu_mul(gemv(Wg,xq), gemv(Wu,xq));  h = sat32(h + gemv(Wd, act_quant(m, 32)))
logits = gemv(Whead, act_quant(rmsnorm(h, norm[60]), 32))
```

## 11. DDR weight image (`golden/out/tinychat_INT8.bin`, written by `golden/weight_writer.py`)
- 128 B file header (magic `TCZ2WGT1`, sizes, offsets of directory / embedding / norms), a 211-entry directory, then matrices in **stream order** (L0 q,k,v,o,gate,up,down … L29, lm_head), each 64-byte aligned.
- Matrix = 64 B header (`MATX`, id, bits, rows, cols, groups, row_bytes, scale_bytes), then rows. Each row = scale block (bf16 × groups, padded to 8 B) followed by the codes (INT8: 1 B per weight; INT4: two weights per byte, the even index in the low nibble). Rows are multiples of 8 bytes (64-bit AXI beats). The precision is a header field, so one bitstream runs any bit map.
- Then the embedding table (49152 × 584 B) and 61 × 576 int32 norm weights.
- Streamed per token: **143.6 MB** (142.9 MB of weights and scales, 0.5% row padding). At 1.6 GB/s that is ≈ 11.1 tok/s.

## 12. Error budget (measured, 2048 held-out chat tokens, vs FP32)

| Variant | top-1 | KL |
|---|---|---|
| fake-quant INT8 (PyTorch, float) | 96.48% | 0.00332 |
| **golden, all hardware approximations (this spec)** | **96.63%** | **0.00350** |
| golden, exact rsqrt | 96.58% | 0.00357 |
| golden, exact sin/cos | 96.97% | 0.00360 |
| golden, exact sigmoid | 96.63% | 0.00365 |
| golden, exact exp | 96.39% | 0.00348 |
| golden, exact division | 97.17% | 0.00331 |
| golden, all exact | 96.88% | 0.00341 |
| golden + INT8 Q (rejected) | 96.78% | 0.00419 |

All the lookup-table approximations together change KL by about 0.0001, which is less than the run-to-run noise
and well under 10% of the quantization error (0.0033). No saturation or overflow happened in any run.
