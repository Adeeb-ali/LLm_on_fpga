"""TinyChat-Z2 v2 runtime: the whole token step runs in the tinychat_core IP (PYNQ 2.5, run as root).

    from tinychat2 import TinyChat2
    tc = TinyChat2()
    tc.chat("What is the capital of Japan?")

The ARM only writes (token, position), starts the IP, and reads back the top-40 (320 bytes).
The KV cache lives in DDR, so a prompt that starts like the previous one (the system prompt)
reuses the cached positions instead of recomputing them.
"""
import os
import struct
import sys
import time

import numpy as np

SRC = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SRC)
sys.path.insert(0, SRC)
from tokenizer import Tokenizer  # noqa: E402

BIT = os.path.join(ROOT, "hw", "tinychat_v2.bit")
MODEL = os.path.join(ROOT, "model")
MAXCTX = 1024
FCLK_MHZ = 142.86   # bitstream misses 150 MHz timing by 0.068 ns; 1000/7 MHz is safe
NL, NKV, ROWW = 30, 3, 8
KV_WORDS = 2 * NL * NKV * MAXCTX * ROWW + 2 * NL * MAXCTX

# s_axilite register map of tinychat_core (HLS/core/.../xtinychat_core_hw.h)
REG = {"ctrl": 0x00, "ret": 0x10, "w0": 0x18, "w1": 0x24, "w2": 0x30, "w3": 0x3c, "kv": 0x48, "out": 0x54,
       "token": 0x60, "pos": 0x68, "emb_word": 0x70, "norm_word": 0x78}


class TinyChat2:
    def __init__(self, weights="tinychat_INT8.bin", fclk_mhz=FCLK_MHZ, verbose=True):
        from pynq import Clocks, Overlay, Xlnk
        t0 = time.time()
        log = print if verbose else (lambda *a, **k: None)
        self.ol = Overlay(BIT)
        if fclk_mhz:
            Clocks.fclk0_mhz = fclk_mhz
        self.fclk = Clocks.fclk0_mhz
        self.ip = self.ol.tinychat_core_0
        xl = Xlnk()
        path = os.path.join(MODEL, weights)
        size = os.path.getsize(path)
        self.w = xl.cma_array((size,), np.uint8, cacheable=1)
        with open(path, "rb") as f:
            f.readinto(memoryview(self.w))
        self.w.flush()
        hdr = bytes(self.w[:128])
        off_emb, off_norm = struct.unpack_from("<QQ", hdr, 52)
        self.kv = xl.cma_array((KV_WORDS,), np.uint64)          # KV cache (12.3 MB)
        self.out = xl.cma_array((40,), np.uint64)               # top-40 result
        r = self.ip.write
        for k in ("w0", "w1", "w2", "w3"):
            r(REG[k], self.w.physical_address)
        r(REG["kv"], self.kv.physical_address)
        r(REG["out"], self.out.physical_address)
        r(REG["emb_word"], off_emb // 8)
        r(REG["norm_word"], off_norm // 8)
        self.tok = Tokenizer(os.path.join(MODEL, "tokenizer.json"))
        self.cached = []          # token ids whose K/V are in the cache, by position
        log("TinyChat-Z2 v2 ready: fclk %.1f MHz, weights %.1f MB + KV %.1f MB in CMA (%.1f s)"
            % (self.fclk, size / 1e6, self.kv.nbytes / 1e6, time.time() - t0))

    def step(self, token_id, pos):
        """Run one token on the FPGA; returns (top-40 ids, top-40 V-format logits)."""
        w = self.ip.write
        w(REG["token"], int(token_id))
        w(REG["pos"], int(pos))
        w(REG["ctrl"], 1)
        while not (self.ip.read(REG["ctrl"]) & 0x2):
            pass
        o = np.array(self.out, dtype=np.uint64)
        ids = (o & 0xFFFFFFFF).astype(np.int64).astype(np.int32)
        vals = (o >> 32).astype(np.uint32).view(np.int32)
        return ids, vals

    def generate(self, prompt_ids, max_new_tokens=256, stream=None):
        """Greedy decoding. Positions already in the KV cache with the same tokens are reused."""
        n_reuse = 0
        while (n_reuse < len(self.cached) and n_reuse < len(prompt_ids) - 1
               and self.cached[n_reuse] == prompt_ids[n_reuse]):
            n_reuse += 1
        self.cached = list(prompt_ids[:n_reuse])
        t0 = time.time()
        ids = None
        for p in range(n_reuse, len(prompt_ids)):
            ids, _ = self.step(prompt_ids[p], p)
            self.cached.append(prompt_ids[p])
        t_prompt = time.time() - t0
        out, pending = [], b""
        t1 = time.time()
        for _ in range(max_new_tokens):
            nxt = int(ids[0])
            out.append(nxt)
            if nxt in self.tok.eos_ids or len(self.cached) >= MAXCTX:
                break
            if stream:
                pending += self.tok.decode_bytes([nxt])
                try:
                    stream(pending.decode("utf-8"))
                    pending = b""
                except UnicodeDecodeError:
                    pass
            ids, _ = self.step(nxt, len(self.cached))
            self.cached.append(nxt)
        t_gen = time.time() - t1
        return out, {"prompt_tokens": len(prompt_ids), "reused_tokens": n_reuse, "prompt_s": t_prompt,
                     "new_tokens": len(out), "gen_s": t_gen, "tok_per_s": len(out) / t_gen if t_gen > 0 else 0.0}

    def chat(self, message, max_new_tokens=256, stream=True, show_stats=True):
        ids = self.tok.encode(self.tok.chat_prompt(message))
        printer = (lambda s: print(s, end="", flush=True)) if stream else None
        out, t = self.generate(ids, max_new_tokens, printer)
        if stream:
            print()
        if show_stats:
            print("[%d prompt tokens (%d reused) in %.2f s | %d new tokens, %.2f tok/s]"
                  % (t["prompt_tokens"], t["reused_tokens"], t["prompt_s"], t["new_tokens"], t["tok_per_s"]))
        self.last_timing = t
        return self.tok.decode(out)
