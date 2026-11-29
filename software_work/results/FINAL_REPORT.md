# TinyChat-Z2 — Software Quantization: Final Report (2026-11-29)

## Decision (updated 2026-11-29)
**Final model: INT8** (chosen by the user after reviewing all metrics; quality is priority 1).
All 211 matrices INT8 (AWQ-folded, RTN, group 32, bf16 scales), 142.9 MB/token (≈11.2 tok/s), ppl +0.26%, chat top-1 97.0%.
Exported to `quant/final/`. The M0 export is kept in `quant/final_M0/` as a possible faster option later.

## Automatic selection (fewest MB/token that passes the gate)
**Automatic pick: M0** — SmolLM2-135M-Instruct, mixed INT8/INT4 weights (AWQ+GPTQ for INT4, RTN for INT8, group 32, bf16 scales), INT8 activations (group 32), INT8 KV cache, INT8 embeddings.

- **58 of 211 matrices INT4**, 153 INT8; output head INT8
- **127.2 MB per token**: 11% less than all-INT8 (142.9 MB), so ≈12.6 tok/s vs ≈11.2 tok/s at 1.6 GB/s
- Passes every quality limit (perplexity, top-1, ARC-E, HellaSwag, TruthfulQA, IFEval)
- M0 export: `quant/final_M0/weights_final.pt` (int codes + bf16 scales per matrix, AWQ-folded norms, INT8 embeddings) and `quant/final/bit_map.json`

## Full test results (held-out data)

| Config | MB/token | INT4 mats | WikiText-2 ppl | Chat top-1 | Chat KL | Demo: same first 32 tok | ARC-E | HellaSwag | TQA-MC2 | IFEval | Gate |
|---|---|---|---|---|---|---|---|---|---|---|---|
| FP32 | 537.9 | 0 | 19.83 | 100% | 0 | 100% | 45.4 | 44.0 | 43.0 | 20.3 | ref |
| INT8 | 142.9 | 0 | 19.88 (+0.26%) | 97.0% | 0.003 | 70% | 46.2 | 43.4 | 43.2 | 18.5 | PASS |
| **M0** | **127.2** | **58** | **20.12 (+1.45%)** | **92.7%** | **0.018** | **32%** | **46.8** | **44.6** | **43.8** | **20.1** | **PASS** |
| M1 | 122.3 | 73 | 20.24 (+2.05%) | 91.5% | 0.027 | 18% | 46.0 | 44.0 | 42.3 | 19.0 | fail (top-1) |
| M2 | 121.8 | 75 | 20.25 (+2.13%) | 91.6% | 0.027 | 22% | 46.6 | 44.6 | 42.2 | 19.8 | fail (top-1) |
| M3 | 121.3 | 77 | 20.26 (+2.16%) | 91.6% | 0.028 | 24% | 46.2 | 43.8 | 42.2 | 19.0 | fail (top-1) |
| INT4 | 75.6 | 211 | 23.14 (+16.7%) | 79.2% | 0.175 | 8% | 48.8 | 44.0 | 44.2 | 17.7 | fail |

Dolly-300 ROUGE-L vs human answers: FP32 0.164, INT8 0.162, M0 0.164, M1 0.160, INT4 0.148.

## INT4 method comparison (all-INT4)
RTN +48.2% ppl · GPTQ +33.0% · AWQ+RTN +33.3% · **AWQ+GPTQ +16.7% (chosen)**. AWQ scales are folded into RMSNorm / up_proj, so they cost nothing in hardware.

## Where INT4 is used in M0 (count out of 30 layers)
q_proj 17 · o_proj 19 · gate_proj 12 · up_proj 5 · down_proj 5 · **k_proj 0 · v_proj 0 · lm_head INT8**. Layers 1–4 and 23 are fully INT8.
Most sensitive matrices: lm_head, L29.down_proj, L18.v_proj, L23.v_proj, L29.up_proj.

## Findings
1. INT8 is near lossless (+0.26% ppl); plain INT4 is unusable at 135M (+48%).
2. The binding limit is top-1 agreement, not perplexity. Allocating right up to 92% on the proxy set gave 91.5% on held-out data, so M0 was allocated with a margin (93.5% on proxy).
3. ARC-E, HellaSwag and TruthfulQA (200–500 items) can't tell the configs apart, not even INT4. The decision rests on perplexity, top-1/KL, IFEval and the generated answers.
4. IFEval has about ±3.4 points of 95% uncertainty; every config except INT4 is within 2 points of FP32.

## Hardware implications
- The unpack unit must support both INT4 (16 weights/beat) and INT8 (8 weights/beat), switched by a per-matrix header.
- K/V projections and the output head are always INT8 in M0.
- The speed gain over INT8 is modest (11%). Bigger gains need QAT or a lower top-1 limit (a quality trade-off for the user to decide).

## Next steps
Golden model (bit-exact, planning/05) using `quant/final/weights_final.pt` (INT8), then the ARM baseline + DDR bandwidth test, then HLS.
