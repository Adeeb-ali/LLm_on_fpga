"""TinyChat-Z2 runtime for the PYNQ-Z2 (PYNQ 2.5, Python 3.6). Run as root (Jupyter does).

    from tinychat import TinyChat
    tc = TinyChat()                          # overlay + 165 MB weights into CMA + ARM library
    print(tc.chat("What is the capital of Japan?"))

v1 "first light": the tinychat_gemv IP on the FPGA does every matrix-vector product; the ARM runs the
rest of the bit-exact golden model (libtinychat.so, built from src/ on first use).
"""
import ctypes
import os
import subprocess
import sys
import time

import numpy as np

SRC = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SRC)
sys.path.insert(0, SRC)
from tokenizer import Tokenizer  # noqa: E402

BIT = os.path.join(ROOT, "hw", "tinychat.bit")
MODEL = os.path.join(ROOT, "model")
LIB = os.path.join(SRC, "libtinychat.so")
VOCAB = 49152


def build_lib(force=False):
    srcs = [os.path.join(SRC, f) for f in ("tinychat_arm.c", "golden.c", "tables.h")]
    if force or not os.path.exists(LIB) or os.path.getmtime(LIB) < max(os.path.getmtime(s) for s in srcs):
        subprocess.check_call(["make", "-C", SRC, "-B", "libtinychat.so"])
    return LIB


class TinyChat:
    def __init__(self, weights="tinychat_INT8.bin", overlay=True, verbose=True):
        from pynq import Overlay, Xlnk
        t0 = time.time()
        self.log = print if verbose else (lambda *a, **k: None)
        self.ol = Overlay(BIT) if overlay else None
        ip = self.ol.ip_dict["tinychat_gemv_0"]["phys_addr"] if overlay else 0x40010000
        self.log("overlay loaded (%.1f s), gemv IP at %s" % (time.time() - t0, hex(ip)))
        xl = Xlnk()
        path = os.path.join(MODEL, weights)
        size = os.path.getsize(path)
        self.w = xl.cma_array((size,), np.uint8, cacheable=1)       # weights: cached for the ARM, flushed for the FPGA
        with open(path, "rb") as f:
            f.readinto(memoryview(self.w))
        self.w.flush()
        self.x = xl.cma_array((4096,), np.uint8)                     # activation buffer (uncached)
        self.y = xl.cma_array((VOCAB,), np.int32)                    # GEMV output (uncached)
        self.log("weights %s: %.1f MB in CMA at %s (%.1f s)" % (weights, size / 1e6, hex(self.w.physical_address),
                                                                time.time() - t0))
        self.lib = ctypes.CDLL(build_lib())
        L = self.lib
        L.tc_init.argtypes = [ctypes.c_void_p, ctypes.c_uint32] * 3 + [ctypes.c_uint32]
        L.tc_step.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
        L.tc_gemv.argtypes = [ctypes.c_int] + [ctypes.c_void_p] * 4
        L.tc_stats.argtypes = [ctypes.c_void_p]
        r = L.tc_init(self.w.ctypes.data, self.w.physical_address, self.x.ctypes.data, self.x.physical_address,
                      self.y.ctypes.data, self.y.physical_address, ip)
        if r < 0:
            raise RuntimeError("tc_init failed: %d" % r)
        self.tok = Tokenizer(os.path.join(MODEL, "tokenizer.json"))
        self.log("ready (%.1f s total)" % (time.time() - t0))

    # ------------------------------------------------------------------ low level
    def use_fpga(self, on=True):
        self.lib.tc_set_fpga(1 if on else 0)

    def reset(self):
        self.lib.tc_reset()

    def step(self, token_id):
        ids = np.zeros(40, np.int32)
        vals = np.zeros(40, np.int32)
        top = self.lib.tc_step(int(token_id), ids.ctypes.data, vals.ctypes.data)
        if top < 0:
            raise RuntimeError("context full")
        return ids, vals

    def gemv(self, mat, xc, xm, xe, rows):
        y = np.zeros(rows, np.int32)
        xc = np.ascontiguousarray(xc, np.int8)
        xm = np.ascontiguousarray(xm, np.int32)
        xe = np.ascontiguousarray(xe, np.int32)
        self.lib.tc_gemv(mat, xc.ctypes.data, xm.ctypes.data, xe.ctypes.data, y.ctypes.data)
        return y

    def stats(self):
        s = np.zeros(3)
        self.lib.tc_stats(s.ctypes.data)
        return {"total_s": s[0], "fpga_s": s[1], "fpga_calls": int(s[2])}

    # ------------------------------------------------------------------ generation
    def generate(self, prompt_ids, max_new_tokens=128, stream=None):
        """Greedy decoding (top-1 of the hardware top-40). Returns (new ids, timing dict)."""
        self.reset()
        t0 = time.time()
        for t in prompt_ids:
            ids, _ = self.step(t)
        t_prompt = time.time() - t0
        out = []
        pending = b""
        t1 = time.time()
        for _ in range(max_new_tokens):
            nxt = int(ids[0])
            out.append(nxt)
            if nxt in self.tok.eos_ids:
                break
            if stream:
                pending += self.tok.decode_bytes([nxt])
                try:
                    stream(pending.decode("utf-8"))
                    pending = b""
                except UnicodeDecodeError:
                    pass
            ids, _ = self.step(nxt)
        t_gen = time.time() - t1
        n = len(out)
        timing = {"prompt_tokens": len(prompt_ids), "prompt_s": t_prompt, "new_tokens": n, "gen_s": t_gen,
                  "tok_per_s": n / t_gen if t_gen > 0 else 0.0, **self.stats()}
        return out, timing

    def chat(self, message, max_new_tokens=128, stream=True, show_stats=True):
        ids = self.tok.encode(self.tok.chat_prompt(message))
        printer = (lambda s: print(s, end="", flush=True)) if stream else None
        out, t = self.generate(ids, max_new_tokens, printer)
        text = self.tok.decode(out)
        if stream:
            print()
        if show_stats:
            print("[%d prompt tokens in %.1f s | %d new tokens, %.2f tok/s | FPGA busy %.0f%% of the time]" %
                  (t["prompt_tokens"], t["prompt_s"], t["new_tokens"], t["tok_per_s"],
                   100 * t["fpga_s"] / max(t["total_s"], 1e-9)))
        self.last_timing = t
        return text
