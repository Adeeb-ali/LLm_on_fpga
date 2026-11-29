# TinyChat-Z2 HLS IP

## tinychat_gemv v1.0: GEMV engine (block H2, mixed INT8/INT4)

`ip/tinychat_hls_tinychat_gemv_1_0.zip`: import into the Vivado IP catalog (vendor `tinychat`, library `hls`).

### What it does
It computes `y = W·x` for one weight matrix, reading the weights straight from the DDR image
(`software_work/golden/out/tinychat_<config>.bin`). It is **bit-exact** with the golden model
(`software_work/docs/fixed_point_spec.md` §4). The precision (8 or 4 bits) is a runtime register, so
one bitstream runs the all-INT8 model, M0 (mixed) or any other bit map.

```
            ┌──────────── tinychat_gemv ─────────────┐
 HP0 ◀─m_axi gmem0─▶ load x ─▶ MAC stage ─FIFO─▶ acc stage ─▶ y rows [0, rowsA)
 HP1 ◀─m_axi gmem1─▶ load x ─▶ MAC stage ─FIFO─▶ acc stage ─▶ y rows [rowsA, rowsA+rowsB)
 GP0 ─s_axilite control─▶ registers, ap_start / ap_done / interrupt
            └────────────────────────────────────────┘
 MAC stage: one 64-bit beat per clock (8 INT8 or 16 INT4 weights) → integer group sums (32 weights)
 acc stage: × weight scale × activation scale, round, 64-bit accumulate, saturate → int32 (V format)
```

### How the ARM uses it (per matrix)
1. Write the activation buffer `x` in DDR: `cols/8` words of INT8 codes, then `ceil(G/4)` words of scales
   (group g: bits 16(g%4)+[7:0] = mantissa m, +[15:8] = exponent e, signed). The C golden model's `act_quant` produces these values.
2. Set `wA` = address of row 0 of the matrix (matrix offset + 64 B header), `wB` = `wA + rowsA·row_bytes`,
   `xA = xB = x`, `yA` = output, `yB = yA + 4·rowsA`, `rowsA = ceil(rows/2)`, `rowsB = rows - rowsA`,
   `cols`, `bits` (from the matrix header). Write `ap_start`, then wait for `ap_done` or the interrupt.

The register map is in `gemv/proj_gemv/sol1/impl/ip/drivers/tinychat_gemv_v1_0/src/xtinychat_gemv_hw.h` (one AXI-Lite slave, `control`).

### Verification
| Step | Result |
|---|---|
| C simulation | **10/10 bit-exact**: INT8 k 192×576, q 576×576, q stress (large scales), o, gate 1536×576, down 576×1536, **head 49152×576**; INT4 q, up, down (M0 weights) |
| RTL co-simulation (Verilog, xsim) | **6/6 bit-exact** (INT8 k, q, q-stress, down; INT4 q, down) |
| Throughput | II = 1 on every loop; co-sim cycles are 99.2% of ideal (down: 59,219 cycles vs 58,752 beats) |

### Resources and timing (Vivado place & route, xc7z020clg400-1, 150 MHz): see `reports/gemv_impl.rpt`
| Resource | Used | Available (XC7Z020) | % | Our limit |
|---|---|---|---|---|
v1.0 final (DSP-optimized: INT4 multipliers in LUTs, shift-add loop counts, one DSP per scale multiply):

| Resource | Used | Available (XC7Z020) | % | Our limit |
|---|---|---|---|---|
| LUT | 9,051 | 53,200 | **17.0%** | ≤ 80% |
| FF | 11,189 | 106,400 | **10.5%** | — |
| DSP48E1 | 18 | 220 | **8.2%** | ≤ 90% |
| BRAM tile (36 Kb) | 16 | 140 | **11.4%** | ≤ 85% |

Timing: **met** at 150 MHz. Post-route critical path is 6.43 ns (target 6.667 ns, slack +0.24 ns).
The earlier, unoptimized build (8,312 LUT, 56 DSP, 6.13 ns) is kept in `ip/v1/` and `reports/v1/`.

### Performance
- Port capacity: 2 × 8 B × 150 MHz = **2.4 GB/s**, above the ~1.6–2.1 GB/s the DDR can give, so the DDR stays the limit.
- One INT8 token (211 matrices, 143.6 MB): ≈ 60 ms of engine time at full port rate. At the realistic DDR rate of 1.6 GB/s that's ≈ 90 ms, about **11 tok/s**.

### Files
- `gemv/gemv.h`, `gemv/gemv.cpp`: the IP source; `gemv/tb_gemv.cpp`: testbench (golden vectors + real weight images)
- `gemv/run_hls.tcl`: full flow (`vitis-run --mode hls --tcl run_hls.tcl`, steps selectable with env `STEPS`)
- `reports/`: C-sim, synthesis, co-sim and implementation reports
