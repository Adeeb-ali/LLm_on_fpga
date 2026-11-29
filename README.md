# TinyChat-Z2: SmolLM2-135M chatbot on the PYNQ-Z2 FPGA

SmolLM2-135M-Instruct, quantized to INT8, running on a PYNQ-Z2 (Zynq XC7Z020). A custom HLS
matrix-vector engine on the FPGA does the matrix products. The ARM runs the rest of a
bit-exact integer model.

## Status (v1 "first light")

| Item | Result |
|---|---|
| Quantization | all-INT8 (W8A8, INT8 KV cache), WikiText-2 perplexity +0.26% vs FP32, top-1 agreement 97% |
| Golden model | Python and C integer models, bit-exact with each other; 31/31 block test vectors pass |
| GEMV IP (HLS) | INT8/INT4 runtime precision, 2 HP ports, II=1, 150 MHz; 9.1k LUT, 18 DSP, 16 BRAM36 |
| On the board | GEMV bit-exact; whole model bit-exact vs golden; 4.2-6.3 tok/s (ARM only: 1.4 tok/s) |

## Layout

```
software_work/                  export, quantization, evaluation (PyTorch)
  tinyllm/  scripts/            quantization library and pipeline steps 01-07
  golden/                       bit-exact golden model (Python + C), weight-image writer, test vectors
  docs/fixed_point_spec.md      every number format, table and rounding rule the hardware uses
  results/                      evaluation results and FINAL_REPORT.md
HLS/gemv/                       GEMV engine: source, testbench, run_hls.tcl
HLS/ip/  HLS/reports/           exported IP and synthesis/co-sim/implementation reports
vivado/bd/                      Vivado block design
jupyter/tinychat/               board files: overlay (hw/), runtime (src/), chat notebook, hardware test
jupyter/quantization_results.ipynb   plots of the quantization study
```

## Rebuild the large files (not in git)

```bash
cd software_work
python -m venv env/venv && env/venv/bin/pip install -r env/requirements.txt
bash scripts/run_all.sh                  # export + quantization + evaluation
python golden/weight_writer.py           # -> golden/out/tinychat_INT8.bin (DDR weight image)
```

## Run on the board

Copy `jupyter/tinychat/` to `/home/xilinx/jupyter_notebooks/tinychat/`, add
`model/tinychat_INT8.bin` plus `tokenizer.json`, `tokenizer_config.json` and `special_tokens_map.json`
(from the Hugging Face model), reboot the board so the CMA memory is free, then open `chat.ipynb`
or run `sudo python3 chat.py`.
