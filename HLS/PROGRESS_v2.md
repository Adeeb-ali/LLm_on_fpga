# TinyChat-Z2 v2 (optimised hardware) progress

Target: 11-12 tokens/s on the PYNQ-Z2 (v1: 3.3-6.3 tok/s). Branch: optimised-tinyllm.

| Time | Step | Status |
|---|---|---|
| 19:29 | Start | branch optimised-tinyllm created; first step = measure real DDR bandwidth on the board |
| 19:32 | Bandwidth test | board not reachable (link 192.168.2.x down); measurement postponed. Design uses 4 weight ports (HP0-HP3) for bandwidth headroom |
| 19:36 | v2 core C-sim | tinychat_core written (whole token on FPGA: embed, 30 layers, attention with KV cache in DDR, top-40); first 6 tokens bit-exact vs golden; full 61-token run + HLS synthesis started |
| 19:44 | v2 core optimisation | first synthesis far over budget (64-bit golden math: 318 DSP / 120k LUT est.); narrowed every operation to exact widths, shared units, sequential top-40; still bit-exact (61/61 tokens); re-synthesising |
| 19:47 | v2 core | all 61 tokens bit-exact after optimisation; est. DSP 161 (73%), LUT est. ~56k before real place&route (HLS over-estimates ~40%); running synthesis + Vivado implementation for real numbers |
