# TinyChat-Z2 v2 (optimised hardware) progress

Target: 11-12 tokens/s on the PYNQ-Z2 (v1: 3.3-6.3 tok/s). Branch: optimised-tinyllm.

| Time | Step | Status |
|---|---|---|
| 19:29 | Start | branch optimised-tinyllm created; first step = measure real DDR bandwidth on the board |
| 19:32 | Bandwidth test | board not reachable (link 192.168.2.x down); measurement postponed. Design uses 4 weight ports (HP0-HP3) for bandwidth headroom |
| 19:36 | v2 core C-sim | tinychat_core written (whole token on FPGA: embed, 30 layers, attention with KV cache in DDR, top-40); first 6 tokens bit-exact vs golden; full 61-token run + HLS synthesis started |
| 19:44 | v2 core optimisation | first synthesis far over budget (64-bit golden math: 318 DSP / 120k LUT est.); narrowed every operation to exact widths, shared units, sequential top-40; still bit-exact (61/61 tokens); re-synthesising |
| 19:47 | v2 core | all 61 tokens bit-exact after optimisation; est. DSP 161 (73%), LUT est. ~56k before real place&route (HLS over-estimates ~40%); running synthesis + Vivado implementation for real numbers |
| 20:02 | **v2 IP COMPLETE** | tinychat_core v2.0 exported (ip/tinychat_hls_tinychat_core_2_0.zip). Vivado P&R: 30,593 LUT (57.5%), 38,950 FF (36.6%), 164 DSP (74.5%), 75.5 BRAM36 (53.9%); timing MET at 150 MHz (6.649 ns); 61/61 tokens bit-exact in C-sim |

## v2.1 -- fix for wrong output on the board (2026-11-30)
- v2.0 on the board: 12 tok/s but wrong tokens (61/61 differ). C-sim, RTL co-sim (1 and 30 layers) were all exact.
- Cause: Vivado 2026.1 synthesis split wide *signed* multiplies over several DSP48E1 with a slice that holds only
  sign bits, and dropped that slice's input registers (DSP report: `(PCIN>>17+(A*B'')')'`, A width 0, AREG=0).
  rmsnorm x_loop then used the sign of the element two clocks later -- confirmed on the board with ramp inputs
  (every wrong/right element matched sign(x[i]) != sign(x[i+2])).
- Fix (core.cpp): every wide signed product is computed as |a|*|b| (unsigned, no sign slice) with the sign applied
  afterwards; attention q.k splits q into a signed high / unsigned low 17-bit half (each fits one DSP).
- C-sim: 61/61 bit-exact. Export (Vivado OOC): LUT 31,928, FF 38,920, DSP 190, BRAM36 75.5;
  post-route 6.709 ns (run at 142.86 MHz). DSP report: no signed sign-only slice left.
- IP: ip/tinychat_hls_tinychat_core_2_1.zip (v2.0 kept in ip/v2_0/).

## v2.2 — no multi-DSP multiply chains at all (2026-11-30)

v2.1 on the board: RMSNorm fixed (layer-0 K/V exact in the ramp test), but the MLP and attention-output paths
were still wrong. The v2.1 "unsigned is harmless" assumption was wrong: every wide multiply that Vivado splits
into a PCIN>>17 DSP cascade is suspect on this Vivado, signed or not (SiLU, RoPE, exp, max, softmax normalise,
head quantizer, value loop). Constant operands at position 0 hid some of them in the ramp tests.

Fix: `umul<WA,WB>()` builds every wide unsigned product from one-DSP partial products (24-bit x 17/16-bit) with
shifts of 24/16 (never 17, so no PCIN>>17 cascade can be inferred); the value loop splits w into a signed high
and an unsigned low 24-bit half; LUT interpolation and the RoPE phase use narrow types; mant_ceil uses 17 bits.

Checks before release:
- C model 61/61 bit-exact vs golden; HLS C-sim 61/61 bit-exact
- v2.2 vs v2.1 C model on 200 tokens: identical top-40 and identical KV cache (all 30 layers, all positions)
- Vivado DSP report of the export: 0 PCIN>>17 slices, 0 zero-width multiplier slices
- ports, register map and driver addresses identical to v2.1
- export impl: LUT 32,764, FF 41,239, DSP 202, BRAM 151 (18K), post-route 6.560 ns (fine at 142.86 MHz)

### v2.2 on the board (PYNQ-Z2, 142.86 MHz) — WORKS
- layer-by-layer: KV cache (all 30 layers, K/V codes + scales) identical to the C model for all 61 positions of
  the golden chat sequence and all 200 positions of a long random sequence; every top-40 identical
  (the same checker on the v2.1 bitstream found 88,450 differing words from layer 1 on)
- test_v2.py: 61/61 positions bit-exact vs golden; 12.55 tok/s at context 16, 11.67 at 256, 10.93 at 512,
  9.68 at 1000; chat answers correct (Tokyo; Python add function; sleep tips)
- user's Vivado build: WNS -0.277 ns against the 150 MHz constraint = +0.057 ns at the 142.86 MHz runtime clock
