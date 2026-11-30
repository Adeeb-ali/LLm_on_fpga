# Evidence

## board/
| File | Shows |
|---|---|
| `test_v1_board.log` | v1 on the board: GEMV bit-exact, 4.2-6.3 tok/s, ARM-only 1.4 tok/s |
| `test_v2_1_broken_board.log` | v2.1 bitstream: wrong output on the board |
| `layer_check_v2_1_broken_61pos.txt` | v2.1: KV cache wrong from layer 1, position 0 |
| `test_v2_2_board.log`, `.json` | v2.2: 61/61 bit-exact, 12.5 tok/s, speed vs context, chat demo |
| `layer_check_v2_2_61pos.txt`, `layer_check_v2_2_200pos.txt` | v2.2: KV cache identical to the C model in all 30 layers |

## vivado_v2/
Routed v2.2 reports: utilization, timing, power, DRC, route status, and `dsp_scan_v2_2.txt`
(no PCIN>>17 cascades). Timing is constrained at 150 MHz (WNS -0.277 ns); the runtime clocks
the PL at 142.86 MHz (7.0 ns), which leaves +0.06 ns.

## HLS (tinychat_core v2.2)
| Path | Content |
|---|---|
| `HLS/reports/core_v2_2/csynth.rpt` | synthesis report: latency, II, resources |
| `HLS/reports/core_v2_2/export_syn.rpt`, `export_impl.rpt` | out-of-context synthesis and implementation of the IP |
| `HLS/ip/tinychat_hls_tinychat_core_2_2.zip` | exported IP used in the bitstream (sha256 in `HLS/ip/SHA256SUMS`) |
| `HLS/core/tb_core.cpp` | C-sim testbench: 61/61 positions bit-exact vs golden |

## How to test
| Where | Command | Result |
|---|---|---|
| PC | `bash verification/run_checks.sh` | same checks without Docker (about 4 min) |
| PC | `docker run --rm -v $PWD/weights:/weights tinychat-z2 check` | golden 31/31 vectors, C model 61/61 bit-exact |
| PC | `cd HLS/core && vitis-run --mode hls --tcl run_hls.tcl` | C-sim 61/61 bit-exact, IP export |
| Board | `sudo python3 test_v2.py` in `optimised_tinyllm/` | bit-exact check, speed vs context, chat (`board/test_v2_2_board.log`) |
| Board + PC | `sudo python3 tools/kv_dump.py`, then `verification/compare_kv.py` | per-layer KV check (`board/layer_check_v2_2_*.txt`) |

## video/
`tinychat_v2_demo.mp4` (1 min 13 s): `chat.ipynb` on the board. Cell 1 loads the v2.2 overlay
(142.9 MHz), then the chatbot answers "What is the capital of India?" (11.68 tok/s) and a follow-up
question typed live. Filmed with a phone in two clips of the same session, joined at the `YOU:` box;
sound removed.

## screenshots/
Browser URLs and tabs are cropped out.

| File | Content |
|---|---|
| `01_chat_v2.png` | `chat.ipynb` on the board, v2.2, 11.4 tok/s |
| `02_block_design_v2.png` | Vivado block design: PS7, tinychat_core, 5 SmartConnects |
| `03_utilization_v2.png` | Vivado utilization by hierarchy |
| `04_timing_v2.png` | Vivado timing summary at the 150 MHz constraint (see note above) |
| `05_speed_v1_vs_v2.png` | chart: ARM only vs v1 vs v2.2 |
| `06_speed_vs_context_v2.png` | chart: v2.2 tok/s vs context length |
| `07_layer_check_v2_1_vs_v2_2.png` | chart: per-layer KV mismatches, v2.1 vs v2.2 |
| `08_quantization_ppl_vs_size.png` | chart: perplexity cost and MB/token per quantization config |
| `09_run_checks_pc.png` | `verification/run_checks.sh` on the PC: golden 31/31, C model 61/61 bit-exact |
| `10_board_setup.jpg` | the PYNQ-Z2 running the design (DONE LED on), with student ID (number blurred) |

Charts 05-08 are made by `make_charts.py` from the files in `board/` and `quantization/results/`.
