# TinyChat-Z2 v2 (optimised): SmolLM2-135M-Instruct, whole token on the FPGA

PYNQ-Z2 board folder: `/home/xilinx/jupyter_notebooks/optimised_tinyllm` (run everything as root).

| Item | Value |
|---|---|
| Bitstream | `hw/tinychat_v2.bit` (tinychat_core IP v2.2) |
| Clock | 142.86 MHz (set by `src/tinychat2.py`) |
| Speed | 12.5 tok/s (context 16), 11.7 (256), 10.9 (512), 9.7 (1000) |
| Correctness | bit-exact vs golden: 61/61 tokens; KV cache equal to the C model in all 30 layers |

## Use

- Notebook: open `chat.ipynb`, run cell 1 once, then cell 2 with your question.
- Terminal: `sudo python3 chat.py`
- Full test (bit-exact + speed + chat): `sudo python3 test_v2.py` -> `results/test_v2.json`
- Layer check dump: `sudo python3 tools/kv_dump.py [ids.bin]`

If loading fails with a CMA (memory) error: reboot the board and try again.

## Folders

| Folder | Contents |
|---|---|
| `hw/` | working bitstream + hwh (v2.2) |
| `src/` | `tinychat2.py` (runtime), `tokenizer.py` |
| `model/` | `tinychat_INT8.bin` + tokenizer files (board only, not in git: 172 MB) |
| `vectors/` | golden token test (61 positions) and a 200-token sequence |
| `results/` | latest test log/json; `old/` = logs of the broken v2.0 and v2.1 builds |
| `tools/` | `kv_dump.py` (layer-by-layer check) |
| `debug/` | scripts used to find the Vivado DSP-cascade bug (history only; on the board also the test images and the broken v2.0/v2.1 bitstreams) |
