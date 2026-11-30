import sys, struct, numpy as np, mmap, os
sys.path.insert(0, "src")
from tinychat2 import TinyChat2
tc = TinyChat2(verbose=False)
size = tc.w.nbytes
hdr = bytes(tc.w[:128]); off_emb, off_norm = struct.unpack_from("<QQ", hdr, 52)
fd = os.open("/dev/mem", os.O_RDWR | os.O_SYNC)
pa = tc.w.physical_address
for name, off in [("start", 0), ("16MB", 16 << 20), ("64MB", 64 << 20), ("100MB", 100 << 20), ("128MB", 128 << 20),
                  ("emb", off_emb), ("emb+tok1", off_emb + 584), ("norm", off_norm), ("end-4k", size - 4096)]:
    a = (pa + off) & ~0xFFF; d = pa + off - a
    m = mmap.mmap(fd, d + 4096, mmap.MAP_SHARED, mmap.PROT_READ, offset=a)
    dram = m[d:d + 256]; m.close()
    cached = bytes(tc.w[off:off + 256])
    print("%-9s off %10d  DDR==cache: %s" % (name, off, dram == cached))
