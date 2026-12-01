# TinyChat-Z2: SmolLM2-135M chatbot on the PYNQ-Z2 FPGA

SmolLM2-135M-Instruct, quantized to INT8, running on a PYNQ-Z2 (Zynq XC7Z020), bit-exact with
an integer golden model.

- **v1**: GEMV engine on the FPGA, rest of the model on the ARM. 4.2-6.3 tok/s.
- **v2.2**: the whole token step on the FPGA (`tinychat_core`). Up to 12.5 tok/s, bit-exact on the board.

## Demo

<!-- Drag evidence/video/tinychat_v2_demo.mp4 into GitHub's editor here; GitHub replaces this comment with a playable video link. -->

[![TinyChat-Z2 demo on YouTube](https://img.youtube.com/vi/73FlTFSkn0U/hqdefault.jpg)](https://youtube.com/shorts/73FlTFSkn0U)

▶️ Watch on YouTube: [TinyChat-Z2 demo](https://youtube.com/shorts/73FlTFSkn0U): the chatbot answering live on the PYNQ-Z2.

## Status v2.2

| Item | Result |
|---|---|
| Core IP (HLS) | whole token per call, C-sim and C model bit-exact 61/61 positions |
| Implementation | 35.8k LUT (67%), 202 DSP (92%), 75.5 BRAM36 (54%); runs at 142.86 MHz |
| On the board | 61/61 positions bit-exact, KV cache identical over 200 positions in all 30 layers |
| Timing | constrained at 150 MHz (WNS -0.277 ns on 7 paths); run at 142.86 MHz (7.0 ns), where slack is +0.06 ns |
| Power | 3.18 W total on-chip, ARM PS7 included (Vivado estimate, medium confidence) |
| Speed | 12.5 tok/s at short context, 9.7 tok/s at 1000 tokens (varies a little per prompt; 11.4-11.7 tok/s in the demo runs) |

## Status v1

| Item | Result |
|---|---|
| Quantization | all-INT8 (W8A8, INT8 KV cache), WikiText-2 perplexity +0.26% vs FP32, top-1 agreement 97% |
| Golden model | Python and C integer models, bit-exact with each other; 31/31 block test vectors pass |
| GEMV IP (HLS) | INT8/INT4 runtime precision, 2 HP ports, II=1, 150 MHz; 9.1k LUT, 18 DSP, 16 BRAM36 |
| On the board | GEMV bit-exact; whole model bit-exact vs golden; 4.2-6.3 tok/s (ARM only: 1.4 tok/s) |

## Layout

```
quantization/                  export, quantization, evaluation (PyTorch)
  tinyllm/  scripts/            quantization library and pipeline steps 01-07
  golden/                       bit-exact golden model (Python + C), weight-image writer, test vectors
  docs/fixed_point_spec.md      every number format, table and rounding rule the hardware uses
  results/                      evaluation results and FINAL_REPORT.md
HLS/gemv/                       GEMV engine: source, testbench, run_hls.tcl
HLS/ip/  HLS/reports/           exported IP and synthesis/co-sim/implementation reports
HLS/core/                       v2 tinychat_core: source, testbench, run_hls.tcl
vivado/bd/                      v1 block design
vivado/v2/                      v2 block design and build_v2.tcl (project + bitstream)
jupyter/tinychat/               v1 board files: overlay (hw/), runtime (src/), chat notebook, hardware test
jupyter/optimised_tinyllm/      v2 board files: overlay, runtime, chat notebook, test_v2.py
jupyter/quantization_results.ipynb   plots of the quantization study
verification/                   C model of the core, KV-cache compare, DSP scan
docker/                         container for the software checks
evidence/                       board logs, Vivado reports, screenshots
```

## Setup

Three parts. A and B are independent; C needs the weight image built in A:

| Part | Needs | What you get |
|---|---|---|
| A. Software checks | Linux PC, Python 3.10 or Docker | golden model + C model of the FPGA core, bit-exact checks |
| B. FPGA build | Vitis HLS + Vivado 2026.1 | IP and bitstream (a ready bitstream is already in git) |
| C. Run on the board | PYNQ-Z2 with the PYNQ v2.5 image | the chatbot at up to 12.5 tok/s |

The weight image `tinychat_INT8.bin` (172 MB) is not in git. Build it with step A2 (or A-Docker `rebuild`).

### A. Software checks: manual

```bash
git clone https://github.com/Adeeb-ali/LLm_on_fpga.git tinyLLM && cd tinyLLM
sudo apt install python3.10-venv gcc g++ make git     # Ubuntu 22.04

# A1. Python environment
python3.10 -m venv quantization/env/venv
source quantization/env/venv/bin/activate
pip install -r requirements.txt

# A2. weight image (downloads SmolLM2-135M-Instruct; several hours on CPU)
cd quantization
TQ_REVISION=12fd25f77366fa6b3b4b768ec3050bf629380bac python -u scripts/01_export.py
python -u scripts/02_reference.py
TQ_FORCE=INT8 bash scripts/run_all.sh
python golden/weight_writer.py               # -> golden/out/tinychat_INT8.bin
cd ..

# A3. checks (about 4 min)
bash verification/run_checks.sh
```

The weight image is correct if its sha256 is
`6a75f65fd42d925d3cdba99d2f4d3cd17bd55b8e9501b8073476508698178f7f` (the image on the board).

### A. Software checks: Docker

Install Docker (`sudo apt install docker.io`, then `sudo usermod -aG docker $USER` and log in again).

```bash
git clone https://github.com/Adeeb-ali/LLm_on_fpga.git tinyLLM && cd tinyLLM
docker build -t tinychat-z2 -f docker/Dockerfile .
mkdir -p weights

docker run --rm -v $PWD/weights:/weights tinychat-z2 rebuild   # builds weights/tinychat_INT8.bin (hours)
docker run --rm -v $PWD/weights:/weights tinychat-z2 check     # bit-exact checks (minutes)
```

If you already have `tinychat_INT8.bin`, put it in `weights/` and run only `check`.

### B. FPGA build (optional)

Needs Vitis HLS and Vivado 2026.1 with the xc7z020 device.

```bash
cd HLS/core && vitis-run --mode hls --tcl run_hls.tcl          # C-sim + synthesis + IP export
cd ../../vivado/v2 && vivado -mode batch -source build_v2.tcl  # bitstream, 40-60 min
```

Output: `vivado/v2/build_v2/tinychat_v2.bit` and `.hwh`. The same files are already in
`jupyter/optimised_tinyllm/hw/`. To use the prebuilt IP instead of running HLS, unzip
`HLS/ip/tinychat_hls_tinychat_core_2_2.zip` into `HLS/ip/ip_repo/tinychat_core_2_2/`.

### C. Run on the board

1. Flash the PYNQ v2.5 image for PYNQ-Z2 to an SD card, boot the board, connect Ethernet.
2. Copy the v2 folder (default password: `xilinx`):
   ```bash
   scp -r jupyter/optimised_tinyllm xilinx@<board-ip>:/home/xilinx/jupyter_notebooks/
   ```
3. Add the model files to `optimised_tinyllm/model/` on the board: `tinychat_INT8.bin` from step A,
   plus the tokenizer files:
   ```bash
   python -c "from huggingface_hub import hf_hub_download as d; [d('HuggingFaceTB/SmolLM2-135M-Instruct', f, revision='12fd25f77366fa6b3b4b768ec3050bf629380bac', local_dir='model') for f in ('tokenizer.json', 'tokenizer_config.json', 'special_tokens_map.json')]"
   scp model/* weights/tinychat_INT8.bin xilinx@<board-ip>:/home/xilinx/jupyter_notebooks/optimised_tinyllm/model/
   ```
4. Reboot the board (`sudo reboot`) so the CMA memory is free.
5. Chat: open `http://<board-ip>:9090`, then `optimised_tinyllm/chat.ipynb`, or on the board
   `cd /home/xilinx/jupyter_notebooks/optimised_tinyllm && sudo python3 chat.py`.
6. Test: `sudo python3 test_v2.py` (bit-exact check, speed, chat; result in `results/test_v2.json`).

v1 (GEMV only) works the same way with `jupyter/tinychat/`.

## Evidence

Demo video of the chatbot on the board: [`evidence/video/tinychat_v2_demo.mp4`](evidence/video/tinychat_v2_demo.mp4)
(also on [YouTube](https://youtube.com/shorts/73FlTFSkn0U)).
Board logs, Vivado reports, screenshots and charts: [`evidence/README.md`](evidence/README.md).

## License

The code in this repository is under the [MIT License](LICENSE). The model, datasets and tools
below keep their own licenses.

## Credits

**Model**
| What | Source | License |
|---|---|---|
| SmolLM2-135M-Instruct (weights, tokenizer) | [Hugging Face, HuggingFaceTB](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) | Apache 2.0 |

The quantized weight image `tinychat_INT8.bin` is derived from SmolLM2 and falls under its Apache 2.0 license.

**Datasets** (calibration and evaluation only, not redistributed)
| Dataset | License |
|---|---|
| [WikiText-2](https://huggingface.co/datasets/Salesforce/wikitext) (Salesforce) | CC BY-SA 3.0 |
| [databricks-dolly-15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k) (Databricks) | CC BY-SA 3.0 |
| [ARC-Easy](https://huggingface.co/datasets/allenai/ai2_arc) (Allen AI) | CC BY-SA 4.0 |
| [HellaSwag](https://github.com/rowanz/hellaswag) | MIT |
| [IFEval](https://huggingface.co/datasets/google/IFEval) (Google) | Apache 2.0 |

**Quantization methods** (implemented here from the papers)
- AWQ: Lin et al., *AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration*, MLSys 2024.
- GPTQ: Frantar et al., *GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers*, ICLR 2023.

**Software and tools**
| What | Used for | License |
|---|---|---|
| [PyTorch](https://pytorch.org) | quantization, evaluation | BSD-3-Clause |
| [Transformers](https://github.com/huggingface/transformers), [Datasets](https://github.com/huggingface/datasets), [huggingface_hub](https://github.com/huggingface/huggingface_hub), [Accelerate](https://github.com/huggingface/accelerate), [safetensors](https://github.com/huggingface/safetensors), [tokenizers](https://github.com/huggingface/tokenizers) | model download, export, evaluation | Apache 2.0 |
| [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) | benchmark evaluation | MIT |
| NumPy, SciPy, pandas, Matplotlib, seaborn | numerics, plots | BSD-3-Clause / PSF-based |
| [HLS arbitrary precision types](https://github.com/Xilinx/HLS_arbitrary_Precision_Types) (AMD/Xilinx) | `ap_int` for the C model, fetched at build time | Apache 2.0 |
| [PYNQ](https://github.com/Xilinx/PYNQ) (AMD/Xilinx) | board runtime, overlay loading | BSD-3-Clause |
| AMD Vitis HLS and Vivado 2026.1 | HLS synthesis, block design, bitstream | AMD proprietary |
| [TUL PYNQ-Z2](https://www.tulembedded.com/FPGA/ProductsPYNQ-Z2.html) | target board | hardware |

`vivado/v2/design_1_v2.tcl` is generated by Vivado, and the exported IP in `HLS/ip/` contains RTL generated
by Vitis HLS. The board tokenizer (`jupyter/*/src/tokenizer.py`) is an independent pure-Python reader of
SmolLM2's `tokenizer.json` (GPT-2 byte-level BPE).

el BPE).
