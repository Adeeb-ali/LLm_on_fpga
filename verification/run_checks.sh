#!/bin/bash
# PC checks: bash verification/run_checks.sh [weights.bin]
set -e
cd "$(dirname "$0")/.."
W=$(realpath "${1:-quantization/golden/out/tinychat_INT8.bin}")
T=quantization/golden/vectors/token/chat_capital_of_japan
O=$(mktemp -d)
make -s -C verification/c_model run_model
gcc -O2 -o quantization/golden/c/check_vectors quantization/golden/c/check_vectors.c -lm

echo "== weight image"
sha256sum "$W"
echo
echo "== 1. golden C model vs block test vectors"
(cd quantization && golden/c/check_vectors "$W" golden/vectors | tail -1)
echo
echo "== 2. C model of the FPGA core (HLS/core/core.cpp) vs golden"
verification/c_model/run_model "$W" $T/ids.bin $O/kv.bin $O/top.bin $T | tail -1
echo
echo "== 3. DSP scan of the v2.2 synthesis (saved result)"
cat evidence/vivado_v2/dsp_scan_v2_2.txt
echo
echo "== 4. board KV cache vs C model, 200 positions (saved result)"
tail -4 evidence/board/layer_check_v2_2_200pos.txt
rm -rf "$O"
