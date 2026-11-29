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
