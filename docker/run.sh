#!/bin/bash
# check:   golden vectors + C model of the core (needs /weights/tinychat_INT8.bin)
# rebuild: quantization pipeline -> /weights/tinychat_INT8.bin
set -e
cd /tinychat
W=/weights/tinychat_INT8.bin
REF_SHA=6a75f65fd42d925d3cdba99d2f4d3cd17bd55b8e9501b8073476508698178f7f
REVISION=12fd25f77366fa6b3b4b768ec3050bf629380bac

case "${1:-check}" in
check)
    [ -f "$W" ] || { echo "missing $W (mount a folder holding tinychat_INT8.bin at /weights)"; exit 2; }
    echo "== weight image sha256"
    sha=$(sha256sum "$W" | cut -d' ' -f1)
    echo "   $sha $([ "$sha" = "$REF_SHA" ] && echo '(same image as on the board)' || echo '(DIFFERENT from the board image)')"
    echo "== 1. golden C model vs 31 block test vectors"
    (cd quantization && golden/c/check_vectors "$W" golden/vectors | tail -3)
    echo "== 2. C model of the FPGA core vs golden, 61 positions"
    T=quantization/golden/vectors/token/chat_capital_of_japan
    verification/c_model/run_model "$W" $T/ids.bin /weights/kv_c_61.bin /weights/top_c_61.bin $T | tail -1
    echo "== 3. C model, 200 positions (for the board layer check)"
    verification/c_model/run_model "$W" verification/vectors/ids200.bin /weights/kv_c_200.bin /weights/top_c_200.bin > /dev/null
    echo "   saved /weights/kv_c_200.bin, /weights/top_c_200.bin"
    echo "   compare with a board dump:  python3 verification/compare_kv.py kv_c_200.bin kv_seq_hw.bin 200"
    ;;
rebuild)
    mkdir -p /weights
    cd quantization
    export TQ_REVISION=$REVISION TQ_FORCE=INT8
    for s in 01_export 02_reference; do echo "== $s"; python -u scripts/$s.py; done
    PY=python bash scripts/run_all.sh
    python -u golden/weight_writer.py
    cp golden/out/tinychat_INT8.bin "$W"
    echo "== done: $W  sha256 $(sha256sum "$W" | cut -d' ' -f1)"
    ;;
*)
    echo "usage: check | rebuild"; exit 2 ;;
esac
