# TinyChat-Z2 HLS progress

| Time | Step | Status |
|---|---|---|
| 15:45 | H2 GEMV engine | design chosen: mixed INT8/INT4 (runtime bits field), 2 HP ports, 64-bit beats, II=1; source written |
| 15:51 | H2 GEMV C-sim | 10/10 cases bit-exact (INT8: k, q, q-stress, o, gate, down, head 49152x576; INT4: q, up, down) |
| 15:53 | H2 GEMV synthesis | II=1 all loops; timing 5.83 ns est. (150 MHz met after splitting MAC and accumulate stages); est. 14.3k LUT (26%), 52 DSP (23%), 40 BRAM18 (14%) -> reducing AXI buffers |
| 16:00 | H2 GEMV co-sim | PASS 6/6 bit-exact in Verilog RTL (INT8 + INT4); cycles 99.2% of ideal (down 576x1536: 59219 vs 58752); BRAM18 cut 40->24 |
| 16:16 | H2 GEMV re-run | single AXI-Lite register map; C-sim 10/10 + co-sim 6/6 PASS again; Vivado implementation running |
| 16:17 | H2 GEMV IP exported | Vivado P&R: 8,312 LUT (15.6%), 10,092 FF (9.5%), 56 DSP (25.5%), 16 BRAM36 (11.4%); timing MET 6.13 ns @ 150 MHz (Fmax ~163 MHz); ip/tinychat_hls_tinychat_gemv_1_0.zip |
| 16:34 | H2 GEMV DSP-optimized | C-sim 10/10, co-sim 6/6 PASS; P&R 9,051 LUT (17.0%), 11,189 FF (10.5%), 18 DSP (8.2%, was 56), 16 BRAM36 (11.4%); timing MET 6.43 ns @ 150 MHz |
